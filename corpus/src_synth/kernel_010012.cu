// task: Simulate multi-asset portfolio value (double) by summing weighted asset paths at each step.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* asset_paths,  // [N][T]: Asset paths for N assets over T time steps
    const double* weights,     // [N]: Weights of each asset in the portfolio
    int N,                     // Number of assets
    int T,                     // Number of time steps
    double* result             // Output: Portfolio value at each time step
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;

    __shared__ double local_sum[256];
    local_sum[threadIdx.x] = 0.0;
    // Removed __syncthreads() here

    for (int n = 0; n < N; ++n) {
        int idx = n * T + t;
        if (idx < N * T) {
            local_sum[threadIdx.x] += asset_paths[idx] * weights[n];
        }
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            local_sum[threadIdx.x] += local_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        result[t] = local_sum[0];  // Race condition here
    }
}
