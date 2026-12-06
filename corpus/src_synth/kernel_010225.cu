// task: Compute the natural logarithm (double) of an array of prices using log.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* prices, double* log_prices, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // Missing __syncthreads() before log calculation
        log_prices[idx] = log(prices[idx]);
    }
}
