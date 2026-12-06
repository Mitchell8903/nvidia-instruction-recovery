// task: MC pricing for a Range Accumulator option (float), summing asset price differences.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   prices: pointer to device array of asset prices [N]
// bounds: N > 0, prices[0] is initial asset price, prices[N-1] is final asset price
// launch: grid stride loop with stride equal to blockDim.x, blockIdx.x and threadIdx.x are valid indices

__device__ float calculate_diff(float prev_price, float current_price) {
    return current_price - prev_price;
}

extern "C" __global__ void kernel_entry(float* prices, float* result, int N) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= N - 1) {
        return; // Bounds check
    }

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    float diff = calculate_diff(prices[idx], prices[idx + 1]);
    
    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    
    atomicAdd(result, diff);
}
