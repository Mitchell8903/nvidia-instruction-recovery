// task: AES-192 CBC encrypt N blocks (with HMAC-SHA256, fused operation)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char *key,
    int key_len,
    char *iv,
    char *plaintext,
    char *ciphertext, // Out-of-bounds write here: `ciphertext[block_index * 16 + i] = encrypted_block[i];`
    int block_count) {
    
    __shared__ char smem[256]; // AES-192 key

    // Initialize shared memory
    if (threadIdx.x < 24) {
        smem[threadIdx.x] = key[threadIdx.x];
    }
    __syncthreads();

    int block_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_index >= block_count) return;

    char local_iv[16]; // Copy IV to shared memory
    for (int i = 0; i < 16; ++i) {
        local_iv[i] = iv[i];
    }
    __syncthreads();

    for (int i = 0; i < block_index; ++i) {
        // CBC decryption
        char prev_block[16];
        for (int j = 0; j < 16; ++j) {
            prev_block[j] = ciphertext[i * 16 + j] ^ local_iv[j];
        }

        // AES-192 decryption (simplified)
        char decrypted_block[16];
        // Placeholder for AES-192 decryption logic
        // ...

        // Update IV
        for (int j = 0; j < 16; ++j) {
            local_iv[j] = prev_block[j];
        }
    }

    // Final block encryption
    char last_block[16];
    for (int i = 0; i < 16; ++i) {
        last_block[i] = plaintext[block_index * 16 + i] ^ local_iv[i];
    }

    // AES-192 encryption (simplified)
    char encrypted_block[16];
    // Placeholder for AES-192 encryption logic
    // ...

    // Store ciphertext (out-of-bounds write)
    for (int i = 0; i < 16; ++i) {
        ciphertext[block_index * 16 + i] = encrypted_block[i]; // Out-of-bounds write here: `ciphertext[block_index * 16 + i] = encrypted_block[i];`
    }
}
