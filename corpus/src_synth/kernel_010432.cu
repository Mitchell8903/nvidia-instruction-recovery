// task: Implied volatility calculation with check for valid volatility range (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   log_returns (device pointer to array of log returns), n (number of elements)
// bounds: n > 0, log_returns[i] is defined for all i in [0, n)
// launch: grid size * block size >= n

extern "C" __global__ void kernel_entry(float* log_returns, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float sum_of_squares = 0.0f;
        for (int i = 0; i < n; ++i) {
            float diff = log_returns[i] - log_returns[idx];
            sum_of_squares += diff * diff;
        }
        // Removed __syncthreads() here
        float volatility = sqrtf(sum_of_squares / (n - 1));
        if (volatility >= 0.01 && volatility <= 2.0f) {
            // valid range
        } else {
            // out of bounds
        }
    }
}
