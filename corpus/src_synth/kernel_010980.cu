// task: Calculate liquidity risk metrics (double, bid-ask spread impact on portfolio value)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   spread: double* - array of bid-ask spreads
//         values: double* - array of portfolio values
// bounds: spread and values arrays have same length, non-empty
// launch: grid-stride loop; valid for any positive grid/block size

__device__ double safe_div(double a, double b) {
    return (b == 0.0) ? 0.0 : a / b;
}

extern "C" __global__ void kernel_entry(const double* spread, const double* values, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return; // bounds check

    // Initialize shared memory
    extern __shared__ double local_spread;
    local_spread = 0.0;
    __syncthreads();

    // Load data into shared memory
    local_spread = spread[idx];
    __syncthreads();

    // Calculate liquidity risk metric (example: bid-ask spread impact on portfolio value)
    double spread_impact = safe_div(local_spread, values[idx]);
    result[idx] = spread_impact;  // WAW race here

    __syncthreads();
}
