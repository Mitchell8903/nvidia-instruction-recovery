// task: SHA-256 hash a single 512-bit block per block.
// injection_type: war_data_race

#include <cuda_runtime.h>

#define SHA256_BLOCK_SIZE 64

extern "C" __global__ void kernel_entry(const unsigned char* input, unsigned char* output) {
    // args:   input - pointer to the input data (512-bit block)
    // bounds: input is at least SHA256_BLOCK_SIZE bytes
    // launch: one block per 512-bit block

    __shared__ unsigned int shared_mem[SHA256_BLOCK_SIZE / sizeof(unsigned int)];

    // Load data into shared memory
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < SHA256_BLOCK_SIZE) {
        shared_mem[threadIdx.x] = *(unsigned int*)((char*)input + idx);
    }

    // Perform SHA-256 operations here
    // This is a placeholder for the actual SHA-256 computation

    // Store result back to global memory (removed __syncthreads())
    if (threadIdx.x < SHA256_BLOCK_SIZE / sizeof(unsigned int)) {
        *(unsigned int*)((char*)output + idx) = shared_mem[threadIdx.x];
    }
}
