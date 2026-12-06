// task: Salsa20 encryption N blocks (cooperative groups for managing output buffer)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key: 16-byte key, nonce: 8-byte nonce, plaintext: input data, ciphertext: output data
// bounds: key is 16 bytes, nonce is 8 bytes, plaintext/ciphertext are N blocks of 64 bytes each
// launch: grid-stride loop over blocks, cooperative groups for managing output buffer

extern "C" __global__ void kernel_entry(const char* key, const char* nonce, const char* plaintext, char* ciphertext) {
    int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long total_blocks = (long long)gridDim.x * blockDim.x;

    for (; block_idx < total_blocks; block_idx += total_blocks) {
        char local_key[16];
        char local_nonce[8];
        memcpy(local_key, key, 16);
        memcpy(local_nonce, nonce + block_idx / 64 * 8, 8);

        // Salsa20 core
        // ... (Salsa20 core implementation goes here)

        // Write to output buffer
        int block_offset = block_idx * 64;
        for (int i = 0; i <= 64; ++i) { // Out-of-bounds read: change '<' to '<='
            ciphertext[block_offset + i] = plaintext[block_offset + i] ^ local_key[i];
        }
    }
}
