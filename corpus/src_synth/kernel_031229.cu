// task: Interpolate porosity to finer grid (float, trilinear interpolation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data_in: input data in float format, 3D volume of size x * y * z
// bounds: data_in is a valid 3D array of dimensions x, y, z
// launch: grid stride loop with (x-1)*(y-1)*(z-1) blocks and 1 thread per block

extern "C" __global__ void kernel_entry(const float* __restrict__ data_in,
                                      float* __restrict__ data_out,
                                      int x, int y, int z,
                                      float dx, float dy, float dz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (x - 1) * (y - 1) * (z - 1)) return;

    int i = idx % (x - 1);
    int j = (idx / (x - 1)) % (y - 1);
    int k = idx / ((x - 1) * (y - 1));

    float x0 = i * dx;
    float y0 = j * dy;
    float z0 = k * dz;

    float xf = x0 + dx * 0.5f;
    float yf = y0 + dy * 0.5f;
    float zf = z0 + dz * 0.5f;

    int i0 = (int)floorf(xf);
    int j0 = (int)floorf(yf);
    int k0 = (int)floorf(zf);

    int i1 = min(i0 + 1, x - 2);
    int j1 = min(j0 + 1, y - 2);
    int k1 = min(k0 + 1, z - 2);

    float tx = xf - i0;
    float ty = yf - j0;
    float tz = zf - k0;

    float v000 = data_in[(k0 * y + j0) * x + i0];
    float v100 = data_in[(k0 * y + j0) * x + i1];
    float v010 = data_in[(k0 * y + (j1 - 1)) * x + i0];
    float v110 = data_in[(k0 * y + (j1 - 1)) * x + i1];
    float v001 = data_in[((k1 - 1) * y + j0) * x + i0];
    float v101 = data_in[((k1 - 1) * y + j0) * x + i1];
    float v011 = data_in[((k1 - 1) * y + (j1 - 1)) * x + i0];
    float v111 = data_in[((k1 - 1) * y + (j1 - 1)) * x + i1];

    float a00 = v000 * (1.0f - tx) + v100 * tx;
    float a10 = v010 * (1.0f - tx) + v110 * tx;
    float a01 = v001 * (1.0f - tx) + v101 * tx;
    float a11 = v011 * (1.0f - tx) + v111 * tx;

    data_out[idx] = a00 * (1.0f - ty) + a10 * ty + a01 * (1.0f - tz) + a11 * tz;
}
