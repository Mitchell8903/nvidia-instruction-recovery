// task: Compute 3D level set reinitialization using Fast Sweeping Method (float, iteration kernel)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float x, float a, float b) {
    return max(a, min(b, x));
}

extern "C" __global__ void kernel_entry(float *d_grid, float h, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx * ny * nz) {
        int i = idx % nx;
        int j = (idx / nx) % ny;
        int k = idx / (nx * ny);

        float center = d_grid[idx];
        float value = center;

        if (i > 0 && i < nx - 1) {
            value = clamp(value, min(center, d_grid[(k * nx * ny + j * nx + i - 1)]), max(center, d_grid[(k * nx * ny + j * nx + i - 1)]));
        }
        if (j > 0 && j < ny - 1) {
            value = clamp(value, min(center, d_grid[(k * nx * ny + j * nx + i) - nx]), max(center, d_grid[(k * nx * ny + j * nx + i) - nx]));
        }
        if (k > 0 && k < nz - 1) {
            value = clamp(value, min(center, d_grid[(k * nx * ny + j * nx + i) - nx * ny]), max(center, d_grid[(k * nx * ny + j * nx + i) - nx * ny]));
        }

        if (value != center) {
            // Inject WAW data race by replacing atomicAdd with a plain write
            d_grid[idx] = value;  // Original: atomicAdd(d_grid + idx, value);
        }
    }
}
