// task: AES-128 ECB encrypt 64 blocks per warp (warp-level processing)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key - AES-128 key, plaintext - input data, ciphertext - output data
// bounds: plaintext and ciphertext must be at least 64 blocks long
// launch: gridDim.x * blockDim.x = number of blocks to encrypt

extern "C" __global__ void kernel_entry(const unsigned char* key, const unsigned char* plaintext, unsigned char* ciphertext) {
    // Shared memory for AES-128 state and subkeys
    __shared__ unsigned char aes_state[64];
    __shared__ unsigned char subkeys[17 * 16]; // 15 rounds + 1 round key

    // Load key into shared memory
    if (threadIdx.x < 16) {
        for (int i = 0; i < 16; ++i) {
            subkeys[i] = key[i];
        }
    }

    // Remove the barrier here to introduce WAR data race
    // __syncthreads();

    // Each thread processes one byte of a block
    int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_idx >= 64) return;

    unsigned char block[16];
    for (int i = 0; i < 16; ++i) {
        block[i] = plaintext[block_idx * 16 + i];
    }

    // Load subkeys into shared memory
    if (threadIdx.x < 16) {
        for (int j = 1; j < 17; ++j) {
            subkeys[j * 16] = subkeys[(j - 1) * 16];
        }
    }

    // AES-128 ECB encryption
    for (int i = 0; i < 16; ++i) {
        aes_state[i] = block[i];
    }

    for (int round = 1; round <= 15; ++round) {
        unsigned char temp[16];
        for (int j = 0; j < 4; ++j) {
            temp[j * 4 + 0] = aes_state[(3 - j) * 4 + 0] ^ subkeys[round * 16 + j * 4];
            temp[j * 4 + 1] = aes_state[(3 - j) * 4 + 1] ^ subkeys[round * 16 + j * 4 + 1];
            temp[j * 4 + 2] = aes_state[(3 - j) * 4 + 2] ^ subkeys[round * 16 + j * 4 + 2];
            temp[j * 4 + 3] = aes_state[(3 - j) * 4 + 3] ^ subkeys[round * 16 + j * 4 + 3];
        }
        aes_state[0] = temp[0];
        aes_state[1] = temp[1];
        aes_state[2] = temp[2];
        aes_state[3] = temp[3];
    }

    // Store ciphertext
    for (int i = 0; i < 16; ++i) {
        ciphertext[block_idx * 16 + i] = aes_state[i];
    }
}
