// task: Compute logarithm (double) of asset prices for log-returns.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   prices: pointer to input asset prices array
// bounds: prices is a valid pointer, length >= gridDim.x * blockDim.x
// launch: any positive grid and block size
extern "C" __global__ void kernel_entry(double* prices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        double value = prices[idx];  // Read before write
        prices[idx] = log(value);     // Swap order of read and write
    }
}
