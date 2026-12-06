// task: BLAKE2b hash a single 128-byte block per thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: 128-byte block, output: 64-byte hash result
// bounds: input must be a 128-byte aligned pointer
// launch: grid size of 1, block size of 32

extern "C" __global__ void kernel_entry(char* input, char* output) {
    // Shared memory for the 128-byte block
    __shared__ char shared_block[128];

    // Thread index
    int tid = threadIdx.x;

    // Load data into shared memory
    if (tid < 128) {
        shared_block[tid] = input[tid];
    }
    __syncthreads();

    // BLAKE2b hash computation (simplified version for illustration)
    // This is a placeholder and should be replaced with actual BLAKE2b code
    output[threadIdx.x] = tid;  // WAW race: multiple threads write to the same memory address without coordination
}
