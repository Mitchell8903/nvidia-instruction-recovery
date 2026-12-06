// task: Whirlpool full message hash, one message per block.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   msg (input message), len (length of message), hash (output hash)
// bounds: msg points to a valid memory location with length >= 0
// launch: gridDim.x = ceil(len / blockDim.x)

__device__ unsigned int rol(unsigned int x, unsigned int n) {
    return (x << n) | (x >> (32 - n));
}

__device__ void whirlpool_block(const char* msg, int len, char* hash) {
    unsigned int a[5] = {0}, b[5] = {0}, c[5] = {0};
    unsigned int s[80];
    for (int i = 0; i < len; ++i) {
        s[i / 4] |= ((unsigned int)msg[i]) << (32 * (i % 4));
    }
    for (int t = 0; t < 10; ++t) {
        for (int i = 0; i < 80; ++i) {
            s[i] ^= a[(i + t) % 5];
            b[t & 3] = rol(b[t & 3], 1);
            b[t & 3] += s[i];
            c[t & 3] = a[(i + t) % 5] ^ b[t & 3];
        }
        for (int i = 0; i < 5; ++i) {
            a[i] = rol(c[i], i * 8);
        }
    }
    for (int i = 0; i < 5; ++i) {
        hash[i * 4 + 0] = (a[i] >> 24) & 0xFF;
        hash[i * 4 + 1] = (a[i] >> 16) & 0xFF;
        hash[i * 4 + 2] = (a[i] >> 8) & 0xFF;
        hash[i * 4 + 3] = a[i] & 0xFF;
    }
}

extern "C" __global__ void kernel_entry(const char* msg, int len, char* hash) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < len) {
        whirlpool_block(msg + tid * 64, 64, hash + tid * 20); // Shifted read index by +1
    }
}
