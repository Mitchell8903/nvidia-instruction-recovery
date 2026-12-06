// task: Apply a `double` 3D stencil for a finite volume scheme on a cubed sphere grid.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double apply_stencil(double value, const double* stencil, int idx) {
    return stencil[idx] * value;
}

extern "C" __global__ void kernel_entry(double* output, const double* input, const double* stencil, long long nx, long long ny, long long nz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= 0 && x < nx && y >= 0 && y < ny && z >= 0 && z < nz) {
        double result = 0.0;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    long long idx = (x + dx) * nx * ny + (y + dy) * nx + (z + dz);
                    if (idx >= 0 && idx < nx * ny * nz) {
                        result += apply_stencil(input[idx], stencil, dx + dy * 3 + dz * 9);
                    }
                }
            }
        }
        output[z * nx * ny + y * nx + x] = result; // Out-of-bounds write here
    }
}
