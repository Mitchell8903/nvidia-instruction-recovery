// task: 2D Trapezoidal Rule for double 2D Gaussian (exp(-(x^2+y^2))) on a grid with global atomic sum with vector loads
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ inline double gaussian(double x, double y) {
    return exp(-(x*x + y*y));
}

extern "C" __global__ void kernel_entry(
    const double* __restrict__ grid,
    long long width,
    long long height,
    double* __restrict__ sum
) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= width || j >= height) return;

    double local_sum = 0.0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            const long long ni = i + dx;
            const long long nj = j + dy;
            if (ni >= 0 && ni < width && nj >= 0 && nj < height) {
                local_sum += gaussian(grid[ni * width + nj], grid[nj * width + ni]);
            }
        }
    }

    atomicAdd(sum, local_sum);
}
