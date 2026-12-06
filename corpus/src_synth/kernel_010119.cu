// task: Compute Conditional Value-at-Risk (CVaR, double) at 99% confidence from sorted returns.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - sorted input array of doubles, n - number of elements in x, threshold - CVaR threshold
// bounds: n > 0, x is sorted in ascending order
// launch: at least one block with enough threads to process all elements

__device__ double calculate_cv_var(double* x, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    // Ensure we don't read out of bounds
    if (tid >= n) return 0.0;

    double sum = 0.0;
    for (long long i = tid; i < n; i += total_threads) {
        sum += x[i];
    }

    // Removed __syncthreads() here to introduce a race condition

    return sum / n;
}

extern "C" __global__ void kernel_entry(double* x, int n, double* result) {
    *result = calculate_cv_var(x, n);
}
