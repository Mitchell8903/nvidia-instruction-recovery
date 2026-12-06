// task: Pre-process market data for historical VaR (float, calculate log returns)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   market_data: input float array of market data (price)
// bounds: market_data is a 1D array with size N
// launch: gridDim.x * blockDim.x must be >= N

extern "C" __global__ void kernel_entry(float* market_data, float* log_returns, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N - 1) {
        // Calculate log return for each pair of consecutive prices
        float current_price = market_data[idx];
        float next_price = market_data[idx + 1];
        
        __syncthreads();
        
        if (threadIdx.x % 2 == 0 && current_price > 0.0f && next_price > 0.0f) {
            log_returns[idx] = log(next_price / current_price);
        } else {
            log_returns[idx] = 0.0f; // Handle zero prices by setting return to zero
        }
    }
}
