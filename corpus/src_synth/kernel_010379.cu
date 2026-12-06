// task: Binomial tree construction (stock price nodes) using shared memory (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   stock_price: current stock price, up_factor: factor for upward movement, down_factor: factor for downward movement
// bounds: grid size must be at least 2, block size must be less than or equal to grid size - 1
// launch: grid_size >= 2 and block_size <= grid_size - 1

extern "C" __global__ void kernel_entry(float* prices, float stock_price, float up_factor, float down_factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Check bounds
    if (idx < gridDim.x) {
        if (idx == 0) {
            prices[idx] = stock_price;
        } else {
            __shared__ float shared_prices[256];
            shared_prices[threadIdx.x] = prices[idx - 1];
            __syncthreads();
            
            int left_idx = idx * 2 - 1;
            int right_idx = idx * 2;
            if (left_idx < gridDim.x) {
                prices[left_idx] = shared_prices[0] * up_factor;
            }
            // Introduce out-of-bounds write
            prices[right_idx + 1] = shared_prices[0] * down_factor; // Shift index by +1
        }
    }
}
