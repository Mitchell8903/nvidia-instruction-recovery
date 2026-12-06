// task: ChaCha20 encryption N blocks (warp per block for state setup)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key: 16-byte key, nonce: 8-byte nonce, plaintext: input data, ciphertext: output data, num_blocks: number of blocks to encrypt
// bounds: key and nonce are fixed length, plaintext and ciphertext must be aligned and large enough for num_blocks
// launch: one warp per block

__device__ void chacha20_rounds(unsigned int state[16], unsigned int rounds) {
    for (unsigned int i = 0; i < rounds; ++i) {
        // Implement ChaCha20 rounds here
        // Example:
        // ...
    }
}

extern "C" __global__ void kernel_entry(const char* key, const char* nonce, const char* plaintext, char* ciphertext, int num_blocks) {
    unsigned int state[16];
    unsigned long long block_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (block_index < num_blocks) {
        // Initialize state
        for (int i = 0; i < 16; ++i) {
            state[i] = key[i % 16] | (nonce[i / 4] << ((i % 4) * 8));
        }

        // ChaCha20 rounds
        chacha20_rounds(state, 20);

        // XOR with plaintext to get ciphertext
        unsigned char* p_plaintext = (unsigned char*)&plaintext[block_index * 64];
        unsigned char* p_ciphertext = (unsigned char*)&ciphertext[block_index * 64];
        for (int i = 0; i < 64; ++i) {
            p_ciphertext[i] = p_plaintext[i] ^ ((state[(i / 4) % 16] >> ((i % 4) * 8)) & 0xFF);
        }
    }
}
