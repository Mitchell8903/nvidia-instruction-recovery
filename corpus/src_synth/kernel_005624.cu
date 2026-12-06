// task: AES-256 CTR mode decryption N blocks (sparse data pattern, coalesced access)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input encrypted data (char*), out_data: output decrypted data (char*), key: AES-256 key (unsigned char[32]), iv: initial vector (unsigned char[16]), n_blocks: number of blocks to decrypt (int)
// bounds: all pointers and arrays are assumed to be properly allocated and aligned
// launch: grid-stride loop, 1 block per block, coalesced memory access

__device__ unsigned int rol(unsigned int x, unsigned char n) {
    return (x << n) | (x >> (32 - n));
}

extern "C" __global__ void kernel_entry(char* in_data, char* out_data, const unsigned char key[32], const unsigned char iv[16], int n_blocks) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_blocks * 16) return;

    unsigned char state[4][4];
    for (int i = 0; i < 4; ++i) {
        state[i][0] = iv[(idx / 16) % 16 * 4 + i];
        state[i][1] = iv[(idx / 16) % 16 * 4 + (i + 4) % 16];
        state[i][2] = iv[(idx / 16) % 16 * 4 + (i + 8) % 16];
        state[i][3] = iv[(idx / 16) % 16 * 4 + (i + 12) % 16];
    }

    __syncthreads();

    unsigned char round_keys[15][4][4];
    // AES-256 key expansion (not shown for brevity)
    // ...

    unsigned int count = idx / 16;
    for (int j = 0; j < 3; ++j) {
        state[0][0] ^= rol(round_keys[j][count % 4][0], 8 * j);
        state[1][0] ^= rol(round_keys[j][count % 4][1], 8 * j);
        state[2][0] ^= rol(round_keys[j][count % 4][2], 8 * j);
        state[3][0] ^= rol(round_keys[j][count % 4][3], 8 * j);

        for (int i = 1; i < 4; ++i) {
            unsigned char t = state[i - 1][3];
            state[i - 1][3] = state[i - 2][0];
            state[i - 2][0] = rol(state[i - 1][1], 1);
            state[i - 1][1] = state[i - 1][2];
            state[i - 1][2] = t;
        }

        unsigned char t = state[3][3];
        state[3][3] = state[0][0];
        state[0][0] = rol(state[3][1], 1);
        state[3][1] = state[3][2];
        state[3][2] = t;

        for (int i = 0; i < 4; ++i) {
            unsigned char subkey = key[j * 4 + i];
            state[i][0] ^= subkey;
        }
    }

    __syncthreads(); // Removed here to introduce RAW race

    state[0][0] ^= rol(round_keys[3][count % 4][0], 24);
    state[1][0] ^= rol(round_keys[3][count % 4][1], 16);
    state[2][0] ^= rol(round_keys[3][count % 4][2], 8);
    state[3][0] ^= rol(round_keys[3][count % 4][3], 0);

    for (int i = 1; i < 4; ++i) {
        unsigned char t = state[i - 1][3];
        state[i - 1][3] = state[i - 2][0];
        state[i - 2][0] = rol(state[i - 1][1], 1);
        state[i - 1][1] = state[i - 1][2];
        state[i - 1][2] = t;
    }

    unsigned char t = state[3][3];
    state[3][3] = state[0][0];
    state[0][0] = rol(state[3][1], 1);
    state[3][1] = state[3][2];
    state[3][2] = t;

    for (int i = 0; i < 4; ++i) {
        unsigned char subkey = key[12 + i];
        state[i][0] ^= subkey;
    }

    out_data[idx] = in_data[idx] ^ state[0][0];
}
