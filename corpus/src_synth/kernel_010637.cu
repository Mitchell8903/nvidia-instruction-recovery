// task: MC pricing for a Digital Barrier Option (float), combining barrier check and digital payoff.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   price: current stock price, strike: barrier strike, digitalPayoff: payoff if barrier is touched
// bounds: price >= 0, strike > 0, digitalPayoff = 0 or 1
// launch: grid stride loop, no dynamic allocation

__device__ bool checkBarrier(float price, float strike) {
    return price < strike;
}

extern "C" __global__ void kernel_entry(float *prices, int numPrices, float strike, int *digitalPayoffs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numPrices) return;

    float price = prices[idx];
    bool isBelowStrike = checkBarrier(price, strike);
    
    __shared__ int sharedDigitalPayoff[1]; // Shared memory for digital payoff
    sharedDigitalPayoff[0] = 0; // Initialize shared memory
    __syncthreads(); // Ensure initialization is visible to all threads

    if (isBelowStrike) {
        sharedDigitalPayoff[0] = 1;
    }
    
    __syncthreads(); // Synchronize before writing back
    
    // Remove the threadIdx.x == 0 guard to allow multiple threads to write
    digitalPayoffs[idx / blockDim.x] = sharedDigitalPayoff[0];
}
