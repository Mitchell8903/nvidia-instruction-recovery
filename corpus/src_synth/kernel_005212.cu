// task: SHA-256 hash, compute 20 rounds of compression per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   message: input message, length: message length in bytes
// bounds: message length must be a multiple of 64 bytes
// launch: grid stride loop, each block computes one chunk

__device__ unsigned int right_rotate(unsigned int x, int n) {
    return (x >> n) | (x << (32 - n));
}

__device__ void transform(unsigned int *state, const unsigned char *message) {
    unsigned int w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((unsigned int)message[i * 4]) << 24 |
               ((unsigned int)message[i * 4 + 1]) << 16 |
               ((unsigned int)message[i * 4 + 2]) << 8 |
               (unsigned int)message[i * 4 + 3];
    }
    for (int i = 16; i < 64; ++i) {
        w[i] = right_rotate(w[i - 3], 17) + w[i - 15] + right_rotate(w[i - 13], 2) + w[i - 6];
    }

    unsigned int a = state[0];
    unsigned int b = state[1];
    unsigned int c = state[2];
    unsigned int d = state[3];
    unsigned int e = state[4];
    unsigned int f = state[5];
    unsigned int g = state[6];
    unsigned int h = state[7];

    for (int i = 0; i < 64; ++i) {
        unsigned int t1 = right_rotate(e, 6) + ((e & f) ^ (~e & g)) + h + w[i] + (unsigned int)((i < 16) ? 0x5a827999 : (i < 32) ? 0x6ed9eba1 : (i < 48) ? 0x8f1bbcdc : 0xca62c1d6);
        unsigned int t2 = right_rotate(a, 2) + ((a & b) ^ (a & c) ^ (b & c));
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

extern "C" __global__ void kernel_entry(unsigned char *message, unsigned int *state) {
    long long offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset * 64 >= gridDim.x * blockDim.x * 64) return;

    transform(&state[offset], &message[offset * 64]);
}
