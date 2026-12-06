// task: AES-192 CBC decrypt large buffer (chunked by cooperative groups)
// injection_type: safe

#include <cuda_runtime.h>

#define AES_BLOCK_SIZE 16

__device__ void aes_decrypt_block(const unsigned char* key, unsigned char* block) {
    // Simplified AES-192 decryption (not fully functional)
    // This is just a placeholder for actual AES-192 decryption logic
}

extern "C" __global__ void kernel_entry(
    const unsigned char* __restrict__ key,
    const unsigned char* __restrict__ iv,
    unsigned char* __restrict__ data,
    int num_blocks) {
    
    unsigned int block_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_id >= num_blocks) return;

    unsigned char local_iv[AES_BLOCK_SIZE];
    __shared__ unsigned char shared_data[AES_BLOCK_SIZE];

    // Load IV and first block of data
    if (threadIdx.x < AES_BLOCK_SIZE) {
        local_iv[threadIdx.x] = iv[block_id * AES_BLOCK_SIZE + threadIdx.x];
        shared_data[threadIdx.x] = data[block_id * AES_BLOCK_SIZE + threadIdx.x];
    }
    __syncthreads();

    // Decrypt first block with IV
    aes_decrypt_block(key, shared_data);

    // XOR decrypted block with previous ciphertext (IV for the first block)
    if (block_id > 0) {
        for (unsigned int i = 0; i < AES_BLOCK_SIZE; ++i) {
            shared_data[i] ^= local_iv[i];
        }
    }

    // Store result
    if (threadIdx.x < AES_BLOCK_SIZE) {
        data[block_id * AES_BLOCK_SIZE + threadIdx.x] = shared_data[threadIdx.x];
    }
}
