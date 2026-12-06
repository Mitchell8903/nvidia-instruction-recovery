// task: Salsa20 decryption N blocks (thread block processes a segment, shared key)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_out[16 * n]: Output buffer for decrypted data
//         d_in[16 * n]: Input buffer for encrypted data
//         d_key[32]: Shared key for decryption
//         n: Number of 16-byte blocks to process
// bounds: n > 0, d_out and d_in are properly aligned, d_key is 32 bytes long
// launch: One block per segment, threads in block process one byte each

extern "C" __global__ void kernel_entry(char *d_out, const char *d_in, const char *d_key, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 16 * n) return;

    const char *key = d_key;
    char *out = d_out + idx;
    const char *in = d_in + idx;

    // Initialize Salsa20 state
    unsigned int state[16];
    for (int i = 0; i < 16; ++i) {
        if (idx < 32) {
            state[i] = *(unsigned int *)(key + idx);
        } else {
            state[i] = *(unsigned int *)(in + idx - 32);
        }
    }

    // Salsa20 core function
    for (int i = 0; i < 8; ++i) {
        unsigned int a[4];
        a[0] = state[0];
        a[1] = state[5] ^ state[13];
        a[2] = state[10] ^ state[14];
        a[3] = state[3] ^ state[11];
        a[1] ^= a[0];
        a[1] += state[8];
        a[1] = (a[1] << 7) | (a[1] >> 25);
        a[2] ^= a[1];
        a[2] += state[9];
        a[2] = (a[2] << 9) | (a[2] >> 23);
        a[3] ^= a[2];
        a[3] += state[10];
        a[3] = (a[3] << 13) | (a[3] >> 19);
        a[0] ^= a[3];
        a[0] += state[11];
        a[0] = (a[0] << 18) | (a[0] >> 14);

        for (int j = 0; j < 4; ++j) {
            state[j] ^= a[j];
            state[j + 5] ^= a[(j + 3) % 4];
            state[j + 10] ^= a[(j + 2) % 4];
            state[j + 15] ^= a[j];
        }
    }

    // Write output
    *out = (*in) ^ ((unsigned char)(state[0] & 0xFF));
}
