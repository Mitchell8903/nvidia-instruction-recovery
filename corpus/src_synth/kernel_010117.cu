// task: Compute historical Value-at-Risk (VaR, double) at 99% confidence from sorted returns.
// injection_type: safe

// args:   sorted_returns: sorted array of returns, n_returns: number of returns
// bounds: sorted_returns is sorted in ascending order, 0 < n_returns <= INT_MAX
// launch: grid-stride loop over indices, no assumptions on block size

#include <cuda_runtime.h>

__device__ double computeVaR(double* sorted_returns, int n_returns) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_returns) return 0.0; // Bounds check
    const double var_index = (double)n_returns * 0.99 - 1.0; // 99% confidence
    const int lower_bound = __float2int_rd(var_index);
    const double fraction = var_index - lower_bound;
    if (lower_bound + 1 >= n_returns) return sorted_returns[lower_bound]; // Bounds check
    return sorted_returns[lower_bound] * (1.0 - fraction) + sorted_returns[lower_bound + 1] * fraction; // Linear interpolation
}

extern "C" __global__ void kernel_entry(double* sorted_returns, double* var_out, int n_returns) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_returns) return; // Bounds check

    const double var_value = computeVaR(sorted_returns, n_returns);
    __shared__ double shared_var[256];
    shared_var[threadIdx.x] = var_value;
    __syncthreads();

    if (threadIdx.x == 0) {
        *var_out = shared_var[0];
    }
}
