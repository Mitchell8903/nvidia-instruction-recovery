// task: Compute Argon2i single memory lane fill operation (32-bit blocks)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char *input,
    unsigned int *output,
    unsigned int lane,
    unsigned int segment_length,
    unsigned int block_size) {
    
    // Shared memory for 32-bit blocks
    __shared__ unsigned int shared_blocks[16];

    // Calculate global index
    long long global_idx = (blockIdx.x * blockDim.x + threadIdx.x) * segment_length;

    // Load data into shared memory with bounds check
    if (global_idx < block_size * segment_length) {
        unsigned int idx = global_idx / 4;
        unsigned int offset = global_idx % 4;
        unsigned int block = input[idx];
        shared_blocks[offset] = block;  // Removed __syncthreads()
        __syncthreads();
    }

    // Perform Argon2i fill operation (example: simple addition)
    if (lane < 32) {
        output[lane] = shared_blocks[lane % 16] + lane;
    }
}
