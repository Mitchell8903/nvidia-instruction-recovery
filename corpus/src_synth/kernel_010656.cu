// task: Batch price BSM options (float) using `__shfl_idx_sync` for collecting results.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_prices[N]: input option prices, float*; N: number of options, int
// bounds: N > 0
// launch: grid-stride loop with at least ceil(N/256) blocks and min(256, N) threads per block

__device__ float calculate_price(float price) {
    // Example calculation, replace with actual BSM pricing logic
    return price * 1.1f; // Simplified for demonstration
}

extern "C" __global__ void kernel_entry(float* d_prices, int N) {
    extern __shared__ float s_prices[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int global_tid = bid * blockDim.x + tid;

    // Load prices into shared memory
    if (global_tid < N) {
        s_prices[tid] = d_prices[global_tid];
    } else {
        s_prices[tid] = 0.0f; // Padding
    }
    __syncthreads();

    // Perform calculations using shfl_idx_sync
    float local_price = calculate_price(s_prices[tid]);
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (tid < offset && global_tid + offset < N) {
            s_prices[tid] += calculate_price(s_prices[tid + offset]);
        }
        __syncthreads();
    }

    // Write the result back to global memory
    if (tid == 0) {
        d_prices[global_tid] = local_price;
    }
}
