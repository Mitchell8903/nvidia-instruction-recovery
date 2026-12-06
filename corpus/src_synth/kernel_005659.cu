// task: AES-256 CTR mode encryption N blocks (with `atomicCAS` for counter synchronization)
// injection_type: safe

// args:   data - input/output block array, ctr - initial counter value, key - 256-bit key, iv - initialization vector
// bounds: data is at least n blocks of 16 bytes, ctr and iv are valid pointers, key is a 32-byte array
// launch: grid stride loop over blocks

#include <cuda_runtime.h>

__device__ void aes_256_encrypt_block(__shared__ unsigned char subkey[4][16], unsigned char *block) {
    // AES-256 encryption implementation (simplified for example)
    for (int i = 0; i < 16; ++i) {
        block[i] ^= subkey[(i / 4)][(i % 4)];
    }
}

__device__ void generate_subkeys(__shared__ unsigned char subkey[4][16], const unsigned char *key, const unsigned char *iv) {
    // Generate subkeys using AES-256 key expansion (simplified for example)
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 16; ++j) {
            subkey[i][j] = iv[j];
        }
    }
}

extern "C" __global__ void kernel_entry(unsigned char *data, unsigned long long *ctr, const unsigned char *key, const unsigned char *iv, int n_blocks) {
    unsigned long long block_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_index >= n_blocks) return;

    __shared__ unsigned char subkey[4][16];
    generate_subkeys(subkey, key, iv);

    // Synchronize to ensure all threads have generated the same subkeys
    __syncthreads();

    unsigned char block[16];
    for (int i = 0; i < 16; ++i) {
        block[i] = data[block_index * 16 + i];
    }

    aes_256_encrypt_block(subkey, block);

    // Update counter using atomicCAS to ensure thread-safe increment
    unsigned long long old_ctr;
    do {
        old_ctr = *ctr;
        (*ctr)++;
    } while (atomicCAS(ctr, old_ctr, old_ctr + 1) != old_ctr);

    for (int i = 0; i < 16; ++i) {
        data[block_index * 16 + i] ^= block[i];
    }
}
