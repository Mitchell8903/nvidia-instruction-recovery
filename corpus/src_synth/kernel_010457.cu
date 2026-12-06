// task: Find minimum value in an array of option prices (double, shared memory reduction).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   prices: pointer to array of option prices, n: number of prices
// bounds: n > 0
// launch: grid-stride loop, single block

extern "C" __global__ void kernel_entry(double* prices, int n) {
    __shared__ double shared_min[256];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;
    
    shared_min[tid] = prices[idx];  // WAW data race here
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_min[tid] = fmin(shared_min[tid], shared_min[tid + s]);
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        prices[blockIdx.x] = shared_min[0];
    }
}
