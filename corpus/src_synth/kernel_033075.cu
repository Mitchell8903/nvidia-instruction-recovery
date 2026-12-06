// task: Generate 512-bit random seed using AES-CTR DRBG (per block, shared state)
// injection_type: oob_write

#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define KEY_LEN 32
#define IV_LEN 16

__device__ void aes_ctr_drbg(unsigned char *key, unsigned char *iv, unsigned char *output) {
    unsigned char block[16];
    unsigned int counter = 0;
    for (int i = 0; i < BLOCK_SIZE / 128; ++i) {
        // Generate block
        block[0] = (counter >> 24) & 0xFF;
        block[1] = (counter >> 16) & 0xFF;
        block[2] = (counter >> 8) & 0xFF;
        block[3] = counter & 0xFF;
        memcpy(block + 4, iv, IV_LEN);

        // Encrypt block
        for (int j = 0; j < KEY_LEN; ++j) {
            output[i * 128 + j] = key[j] ^ block[j];
        }

        // Increment counter
        if (++counter == 0) {
            memcpy(iv, block + IV_LEN, IV_LEN);
        }
    }
}

extern "C" __global__ void kernel_entry(char *key, char *iv, char *output) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int offset = bid * blockDim.x + tid;

    // Shared memory for key and iv
    __shared__ unsigned char s_key[KEY_LEN];
    __shared__ unsigned char s_iv[IV_LEN];

    // Initialize shared memory
    if (tid < KEY_LEN) {
        s_key[tid] = key[offset + tid];
    }
    if (tid < IV_LEN) {
        s_iv[tid] = iv[offset + tid];
    }
    __syncthreads();

    // Generate 512-bit random seed using AES-CTR DRBG
    unsigned char block[64];
    aes_ctr_drbg(s_key, s_iv, block);

    // Store the result in global memory
    if (tid < 64) {
        output[offset + tid + 1] = block[tid]; // OOB WRITE vulnerability
    }
}
