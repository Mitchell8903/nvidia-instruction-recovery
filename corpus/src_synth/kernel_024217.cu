// task: Trilinear 3D volume interpolation (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float trilinear_interpolate(float* data, int dimx, int dimy, int dimz, float x, float y, float z) {
    int ix = static_cast<int>(floorf(x));
    int iy = static_cast<int>(floorf(y));
    int iz = static_cast<int>(floorf(z));
    float fx = x - ix;
    float fy = y - iy;
    float fz = z - iz;

    if (ix < 0 || ix >= dimx - 1 || iy < 0 || iy >= dimy - 1 || iz < 0 || iz >= dimz - 1) {
        return 0.0f; // Boundary check
    }

    float* d = data + iz * dimx * dimy + iy * dimx + ix;
    float v000 = *(d);
    float v100 = *(d + 1);
    float v010 = *(d + dimx);
    float v110 = *(d + dimx + 1);
    float v001 = *(d + dimx * dimy);
    float v101 = *(d + dimx * dimy + 1);
    float v011 = *(d + dimx * dimy + dimx);
    float v111 = *(d + dimx * dimy + dimx + 1);

    return (v000 * (1 - fx) * (1 - fy) * (1 - fz)
            + v100 * fx * (1 - fy) * (1 - fz)
            + v010 * (1 - fx) * fy * (1 - fz)
            + v110 * fx * fy * (1 - fz)
            + v001 * (1 - fx) * (1 - fy) * fz
            + v101 * fx * (1 - fy) * fz
            + v011 * (1 - fx) * fy * fz
            + v111 * fx * fy * fz);
}

extern "C" __global__ void kernel_entry(float* output, float* input, int dimx, int dimy, int dimz, float scalex, float scaley, float scalez) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dimx * dimy * dimz) return;

    float x = static_cast<float>(idx % dimx);
    float y = static_cast<float>((idx / dimx) % dimy);
    float z = static_cast<float>(idx / (dimx * dimy));

    x *= scalex;
    y *= scaley;
    z *= scalez;

    output[idx] = trilinear_interpolate(input, dimx, dimy, dimz, x, y, z); // Removed if (threadIdx.x == 0)
}
