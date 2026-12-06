// task: SHA-512 hash, for messages requiring 2 blocks, one message per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_input: input data, d_output: output hash
// bounds: gridDim.x * blockDim.x == number of blocks to process (2 for SHA-512)
// launch: 2 blocks per message

extern "C" __global__ void kernel_entry(char* d_input, char* d_output) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x * blockDim.x / 2) return;

    // Placeholder for SHA-512 computation
    // Each thread computes one half of the hash
    // Actual SHA-512 implementation goes here

    // Example: Just copy input to output for demonstration
    char block_data[1024];
    __syncthreads();
    if (tid < 512) {
        block_data[tid] = d_input[tid * 2]; // Assuming each message is 2x larger than a half-block
    }
    __syncthreads();

    if (tid < 256) {
        block_data[tid] = d_input[tid * 4];
    }
    __syncthreads();

    if (tid < 128) {
        block_data[tid] = d_input[tid * 8];
    }
    __syncthreads();

    if (tid < 64) {
        block_data[tid] = d_input[tid * 16];
    }
    __syncthreads();

    if (tid < 32) {
        block_data[tid] = d_input[tid * 32];
    }
    __syncthreads();

    if (tid == 0) {
        d_output[blockIdx.x] = block_data[1]; // Out-of-bounds read vulnerability
    }
}
