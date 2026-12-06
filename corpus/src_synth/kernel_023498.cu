// task: 2D Gauss-Seidel iteration for Laplace equation (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input grid, n - grid size
// bounds: 0 <= i < n, 0 <= j < n
// launch: 1D block with blockDim.x threads

__device__ double gaussian(double d) {
    return exp(-d * d);
}

extern "C" __global__ void kernel_entry(double* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double sum = 0.0;
    if (i > 0) sum += gaussian(i - 1);
    if (i < n - 1) sum += gaussian(i + 1);

    // Injected race: __syncthreads() removed to introduce RAW data race
    x[i] = sum / 2.0;  // Race condition here due to missing sync
}
