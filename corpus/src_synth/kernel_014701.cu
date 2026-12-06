// task: Generate uniform int numbers (Xorshift32) into a fixed-size circular buffer in shared memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   base_seed: Initial seed for Xorshift32
// bounds: gridDim.x and blockDim.x must be positive, blockIdx.x and threadIdx.x are valid indices
// launch: 1D grid, 1D block

__device__ uint xorshift32(uint state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

extern "C" __global__ void kernel_entry(unsigned int* output_buffer, unsigned int base_seed, int buffer_size) {
    extern __shared__ unsigned int shared_state[];

    // Initialize shared state
    int idx = threadIdx.x;
    if (idx < buffer_size) {
        shared_state[idx] = xorshift32(base_seed + idx);
    }
    __syncthreads();

    // Fill output buffer with values from shared memory
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (global_idx < buffer_size) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        output_buffer[global_idx] = shared_state[idx];
        global_idx += gridDim.x * blockDim.x;
    }
}
