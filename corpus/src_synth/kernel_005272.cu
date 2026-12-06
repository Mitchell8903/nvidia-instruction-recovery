// task: SHA-512 hash N variable-length messages, one message per block.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   messages: pointer to an array of variable-length message blocks
// bounds: messages must be aligned to 64 bytes, each block size is a multiple of 128 bytes
// launch: grid size: (N + 255) / 256, block size: 256

__device__ __forceinline__ unsigned long long rotl(unsigned long long x, int k) {
    return (x << k) | (x >> (64 - k));
}

__device__ __forceinline__ void sha512_block(unsigned long long *state, const unsigned char *block) {
    unsigned long long h[8] = {0};
    for (int i = 0; i < 8; ++i) {
        h[i] = state[i];
    }

    unsigned long long w[80] = {0};
    for (int t = 0; t < 16; ++t) {
        w[t] = block[t * 8 + 0] | (static_cast<unsigned long long>(block[t * 8 + 1]) << 8) |
               (static_cast<unsigned long long>(block[t * 8 + 2]) << 16) |
               (static_cast<unsigned long long>(block[t * 8 + 3]) << 24) |
               (static_cast<unsigned long long>(block[t * 8 + 4]) << 32) |
               (static_cast<unsigned long long>(block[t * 8 + 5]) << 40) |
               (static_cast<unsigned long long>(block[t * 8 + 6]) << 48) |
               (static_cast<unsigned long long>(block[t * 8 + 7]) << 56);
    }
    for (int t = 16; t < 80; ++t) {
        w[t] = rotl(w[t - 15] ^ w[t - 2], 1) + w[t - 7];
    }

    unsigned long long a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], h_ = h[7];
    for (int t = 0; t < 80; ++t) {
        unsigned long long T1 = rotl(a, 12) + e + rotl(T1, 7) + ((T1 & b) ^ (~T1 & c));
        unsigned long long T2 = rotl(e, 16) + h_ + rotl(T2, 19) + (e & f) ^ (e & g) ^ (f & g);
        h_ = g;
        g = f;
        f = e;
        e = d + T1;
        d = c;
        c = b;
        b = a;
        a = T1 + T2;
    }

    for (int i = 0; i < 8; ++i) {
        state[i] += h[i];
    }
}

extern "C" __global__ void kernel_entry(unsigned char *messages, unsigned long long *states, int num_messages) {
    const int block_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_index >= num_messages) return;

    unsigned char *message_block = messages + block_index * 128;
    if (threadIdx.x < 256) { __syncthreads(); }
    sha512_block(states + block_index, message_block);
}
