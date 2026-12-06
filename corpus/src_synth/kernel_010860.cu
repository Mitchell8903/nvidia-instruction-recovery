// task: Pre-process market data for historical VaR (double, calculate log returns)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input array of double values representing asset prices
// bounds: data must have at least n elements where n is the number of threads per block
// launch: grid-stride loop with n threads per block, at least one block

__device__ void log_return(double price, double prev_price, double* result) {
    *result = log(price / prev_price);
}

extern "C" __global__ void kernel_entry(const double* data, double* results, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < length - 1) {
        double price = data[idx];
        double prev_price = data[idx + 1];
        
        // Remove the synchronization barrier
        __syncthreads();
        
        log_return(price, prev_price, &results[idx]);
    }
}
