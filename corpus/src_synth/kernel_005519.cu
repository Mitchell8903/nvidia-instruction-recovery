// task: AES-128 CFB mode encrypt N blocks (128-bit feedback, shared IV)
// injection_type: divergent_thread

// args:   in_data[plaintext], out_data[ciphertext], key[16 bytes], iv[16 bytes], n_blocks[num of blocks]
// bounds: n_blocks > 0
// launch: gridDim.x * blockDim.x >= n_blocks

#include <cuda_runtime.h>

__device__ void aes_encrypt(unsigned char* data, unsigned char* key) {
    // AES encryption implementation (simplified for illustration)
    // This is a placeholder function and should be replaced with actual AES-128 encryption
}

extern "C" __global__ void kernel_entry(unsigned char* in_data, unsigned char* out_data, unsigned char* key, unsigned char* iv, int n_blocks) {
    const int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_idx >= n_blocks) return;

    unsigned char local_iv[16];
    __syncthreads();
    for (int i = 0; i < 16; ++i) {
        local_iv[i] = iv[i];
    }
    __syncthreads();

    aes_encrypt(local_iv, key);

    for (int i = 0; i < 16; ++i) {
        out_data[block_idx * 16 + i] = in_data[block_idx * 16 + i] ^ local_iv[i];
    }

    // Update IV
    unsigned char temp[16];
    __syncthreads();
    if (threadIdx.x < 8) {  // Introduce barrier divergence
        for (int i = 0; i < 16; ++i) {
            temp[i] = out_data[block_idx * 16 + i];
        }
    }
    __syncthreads();

    aes_encrypt(local_iv, key);
    if (threadIdx.x < 8) {  // Introduce barrier divergence
        for (int i = 0; i < 16; ++i) {
            iv[i] = local_iv[i] ^ temp[i];
        }
    }
}
