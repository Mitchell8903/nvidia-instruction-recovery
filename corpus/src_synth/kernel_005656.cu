// task: AES-128 ECB decrypt N blocks (optimized for small, multiple inputs)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define BLOCK_SIZE 32

__device__ void aes_decrypt_block(const char* key, char* block) {
    // Dummy implementation of AES-128 ECB decryption
    for (int i = 0; i < 16; ++i) {
        block[i] ^= key[i];
    }
}

extern "C" __global__ void kernel_entry(const char* key, char* input, char* output, int num_blocks) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_blocks) {
        aes_decrypt_block(key, &input[idx * 16]);
        // Removed syncthreads
        output[idx * 16] = input[idx * 16];
    }
}
