// task: Calculate daily returns (float) from simulated asset prices (P_t / P_{t-1} - 1).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prices: input array of asset prices (float), n: number of elements
// bounds: prices is not null, n > 0
// launch: grid stride loop, each thread calculates one return, bounds check inside the kernel

__device__ float calculate_return(float prev_price, float curr_price) {
    return (curr_price - prev_price) / prev_price;
}

extern "C" __global__ void kernel_entry(float* prices, float* returns, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n - 1) {
        returns[index] = calculate_return(prices[index], prices[index + 1]);
        __syncthreads(); // Missing synchronization barrier
    }
}
