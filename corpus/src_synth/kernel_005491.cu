// task: AES-256 CTR mode encryption N blocks (pre-expanded key, shared counter base)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to input data, blocks: number of 16-byte blocks, key: pre-expanded AES-256 key, counter_base: base value for the shared counter
// bounds: blocks > 0, key is valid AES-256 expanded key, counter_base is a valid unsigned long long
// launch: gridDim.x * blockDim.x >= blocks

extern "C" __global__ void kernel_entry(unsigned char* input_data, int blocks, unsigned char* key, unsigned long long counter_base) {
    const int block_idx = blockIdx.x;
    const int thread_idx = threadIdx.x;
    const int block_size = blockDim.x;

    // Initialize shared memory for AES counter
    extern __shared__ unsigned long long shared_counter[];
    if (thread_idx == 0) {
        shared_counter[0] = counter_base + (long long)block_idx * blockDim.x + thread_idx;
    }
    __syncthreads();

    // Each thread processes one block
    for (int i = thread_idx; i < blocks; i += block_size) {
        unsigned char* in_block = input_data + i * 16;

        // AES encryption using the shared counter as nonce
        for (int j = 0; j < 16; ++j) {
            in_block[j] ^= key[shared_counter[i % blockDim.x] >> 24];
            // WAW race introduced: plain non-atomic write instead of atomic operation
            shared_counter[i % blockDim.x]++;
        }
    }
}
