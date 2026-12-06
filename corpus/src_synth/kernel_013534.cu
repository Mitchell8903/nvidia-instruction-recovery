// task: 3D FDK backprojection, trilinear interpolation, double, atomic accumulation
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input volume data, out: output projection data, x: input x coords, y: input y coords, z: input z coords, w: weights, dims: dimensions of input volume, size: size of input volume, proj_size: size of output projection
// bounds: 0 <= x < dims[0], 0 <= y < dims[1], 0 <= z < dims[2], dims[0] * dims[1] * dims[2] <= size, proj_size <= size
// launch: grid stride loop over x, y, z

__device__ double trilinear_interpolate(double* data, int* dims, int idx, float x, float y, float z) {
    int ix = (int)x, iy = (int)y, iz = (int)z;
    float rx = x - ix, ry = y - iy, rz = z - iz;
    int idx0 = iz * dims[1] * dims[0] + iy * dims[0] + ix;
    double v1 = data[idx0];
    double v2 = data[idx0 + 1];
    double v3 = data[idx0 + dims[0]];
    double v4 = data[idx0 + dims[0] + 1];
    double v5 = data[idx0 + dims[1] * dims[0]];
    double v6 = data[idx0 + dims[1] * dims[0] + 1];
    double v7 = data[idx0 + dims[1] * dims[0] + dims[0]];
    double v8 = data[idx0 + dims[1] * dims[0] + dims[0] + 1];
    double v9 = (1 - rx) * v1 + rx * v2;
    double v10 = (1 - rx) * v3 + rx * v4;
    double v11 = (1 - rx) * v5 + rx * v6;
    double v12 = (1 - rx) * v7 + rx * v8;
    return ((1 - ry) * v9 + ry * v10) * (1 - rz) + ((1 - ry) * v11 + ry * v12) * rz;
}

extern "C" __global__ void kernel_entry(double* in, double* out, float* x, float* y, float* z, float* w, int* dims, int size, int proj_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= proj_size) return;

    float xi = __ldg(x + idx);
    float yi = __ldg(y + idx);
    float zi = __ldg(z + idx);
    float wi = __ldg(w + idx);

    int ix = (int)xi, iy = (int)yi, iz = (int)zi;
    if (ix < 0 || ix >= dims[0] - 1 || iy < 0 || iy >= dims[1] - 1 || iz < 0 || iz >= dims[2] - 1) {
        out[idx] += wi * trilinear_interpolate(in, dims, idx, xi + 0.5f, yi + 0.5f, zi + 0.5f);
    } else {
        int idx0 = iz * dims[1] * dims[0] + iy * dims[0] + ix;
        __syncthreads(); // Remove this barrier to introduce a raw data race
        out[idx] += wi * (in[idx0] + in[idx0 + 1] + in[idx0 + dims[0]] + in[idx0 + dims[0] + 1]);
    }
}
