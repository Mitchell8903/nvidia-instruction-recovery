// task: AES-192 XTS decrypt N units (with custom tweak function, per-thread)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input/output block data, aes_key: AES-192 key, tweak_func: pointer to tweak function, num_blocks: number of blocks to decrypt
// bounds: data must be aligned to 16 bytes, aes_key must be a valid 192-bit AES key, tweak_func must be thread-safe and stateless
// launch: one block per block; threads in block depend on aes_key expansion and tweak function

extern "C" __global__ void kernel_entry(char* data, const char* aes_key, unsigned long long (*tweak_func)(long long), int num_blocks) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_blocks * 4) return; // Each block contains 4 blocks

    long long tweak = tweak_func(tid / 4);
    char* block = data + tid * 16;

    // Load key schedule
    char exp_key[24];
    for (int i = 0; i < 24; ++i) {
        exp_key[i] = aes_key[i];
    }

    // Perform decryption
    for (int round = 9; round > 0; --round) {
        // Mix Columns and Add Round Key
        char temp[16];
        for (int i = 0; i < 4; ++i) {
            unsigned int b0 = block[i * 4] ^ block[(i + 1) * 4] ^ block[(i + 2) * 4] ^ block[(i + 3) * 4];
            unsigned int b1 = block[i * 4] ^ ((block[(i + 1) * 4] << 8) | (block[(i + 2) * 4] >> 8)) ^ ((block[(i + 3) * 4] << 16) | (block[(i + 2) * 4] >> 16)) ^ exp_key[i * 4];
            unsigned int b2 = block[i * 4] ^ ((block[(i + 1) * 4] << 16) | (block[(i + 2) * 4] >> 16)) ^ ((block[(i + 3) * 4] << 8) | (block[(i + 2) * 4] >> 8)) ^ exp_key[i * 4 + 1];
            unsigned int b3 = block[i * 4] ^ block[(i + 1) * 4] ^ ((block[(i + 2) * 4] << 8) | (block[(i + 3) * 4] >> 8)) ^ exp_key[i * 4 + 2];

            temp[i * 4] = b0;
            temp[(i + 1) * 4] = b1;
            temp[(i + 2) * 4] = b2;
            temp[(i + 3) * 4] = b3;
        }

        // Add Round Key
        for (int i = 0; i < 16; ++i) {
            block[i] ^= exp_key[i];
        }

        // Shift rows and XOR with tweak
        if (tid % 2 == 0) { // Remove serialisation guard
            block[0] ^= ((tweak >> 8 * 0) & 0xFF);
            block[4] ^= ((tweak >> 8 * 2) & 0xFF);
            block[8] ^= ((tweak >> 8 * 4) & 0xFF);
            block[12] ^= ((tweak >> 8 * 6) & 0xFF);
        }

        // Update key schedule for next round
        for (int i = 0; i < 24; ++i) {
            exp_key[i] ^= exp_key[(i + 16) % 24];
        }
    }

    // Final Add Round Key
    if (tid % 2 == 0) { // Remove serialisation guard
        for (int i = 0; i < 16; ++i) {
            block[i] ^= exp_key[i];
        }
    }
}
