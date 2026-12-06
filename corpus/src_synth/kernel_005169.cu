// task: SHA-256 compression function for one pre-scheduled block per block.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for global memory access
    if (idx >= 64) return;

    // Initialize shared memory before reading
    extern __shared__ char shared_block[];
    shared_block[threadIdx.x] = input[idx];
    __syncthreads();

    // Perform SHA-256 compression on the block
    // This is a simplified example, actual SHA-256 implementation would be more complex
    char result;
    for (int i = 0; i < 32; ++i) {
        result ^= shared_block[i];
    }

    // Bounds check for global memory access
    if (blockIdx.x < 256) {
        output[blockIdx.x] = result; // Removed the if (threadIdx.x == 0) guard
    }
}
