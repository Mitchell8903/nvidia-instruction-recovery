// task: AES-128 encrypt N blocks (dynamic key schedule, per-block)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char *key,
    const char *plaintext,
    char *ciphertext,
    int block_count)
{
    long long block_idx = blockIdx.x + blockIdx.y * gridDim.x;
    if (block_idx >= block_count) {
        return;
    }

    const unsigned char *k = reinterpret_cast<const unsigned char *>(key);
    const unsigned char *p = reinterpret_cast<const unsigned char *>(plaintext + block_idx * 16);
    unsigned char *c = reinterpret_cast<unsigned char *>(ciphertext + block_idx * 16);

    // AES-128 encryption
    unsigned int state[4];
    for (int i = 0; i < 4; ++i) {
        state[i] = ((unsigned int)p[i * 4]) << 24 | 
                   ((unsigned int)p[i * 4 + 1]) << 16 |
                   ((unsigned int)p[i * 4 + 2]) << 8  |
                   ((unsigned int)p[i * 4 + 3]);
    }

    // Key schedule (dynamic for each block)
    unsigned int round_keys[15];
    for (int i = 0; i < 16; ++i) {
        round_keys[i] = k[i];
    }
    for (int i = 16; i < 48; ++i) {
        round_keys[i] = (round_keys[i - 15] << 25) | (round_keys[i - 15] >> 7);
        round_keys[i] ^= 0xE9B6C7A4;
    }
    for (int i = 48; i < 60; ++i) {
        round_keys[i] = (round_keys[i - 15] << 25) | (round_keys[i - 15] >> 7);
        round_keys[i] ^= round_keys[i - 4];
    }
    for (int i = 60; i < 72; ++i) {
        round_keys[i] = (round_keys[i - 15] << 25) | (round_keys[i - 15] >> 7);
        round_keys[i] ^= round_keys[i - 4];
    }
    for (int i = 72; i < 84; ++i) {
        round_keys[i] = (round_keys[i - 15] << 25) | (round_keys[i - 15] >> 7);
        round_keys[i] ^= round_keys[i - 4];
    }

    // Encryption rounds
    for (int r = 0; r < 9; ++r) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent thread barrier
        state[0] ^= round_keys[r * 6 + 0];
        state[1] ^= round_keys[r * 6 + 1];
        state[2] ^= round_keys[r * 6 + 2];
        state[3] ^= round_keys[r * 6 + 3];

        for (int i = 0; i < 4; ++i) {
            unsigned int t = state[i];
            state[i] = ((t << 1) & 0xFFFFFFFE) ^ ((t >> 7) & 0x87);
        }

        state[0] ^= round_keys[r * 6 + 4];
        state[1] ^= round_keys[r * 6 + 5];
    }

    // Final key addition
    for (int i = 0; i < 4; ++i) {
        state[i] ^= round_keys[9 * 6 + i];
    }

    // Write output
    for (int i = 0; i < 4; ++i) {
        c[i * 4]     = (state[i] >> 24) & 0xFF;
        c[i * 4 + 1] = (state[i] >> 16) & 0xFF;
        c[i * 4 + 2] = (state[i] >> 8)  & 0xFF;
        c[i * 4 + 3] = (state[i])     & 0xFF;
    }
}
