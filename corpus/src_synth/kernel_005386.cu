// task: BLAKE2b full message hash, one message per block.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   msg: Pointer to input message data, len: Length of the message in bytes, out: Pointer to output hash data
// bounds: msg must be aligned to 64-byte boundary, len is a multiple of 512 bytes, out points to valid memory for 64 bytes
// launch: At least one block with at least 8 threads

__device__ __forceinline__
unsigned long long rotl(unsigned long long x, unsigned char k) {
    return (x << k) | (x >> (64 - k));
}

__device__ __forceinline__
unsigned long long blake2b_f(unsigned long long *h, unsigned long long *m, unsigned char *t) {
    m[0] ^= rotl(m[1], 17); h[0] += m[0]; m[0] = rotl(m[0], 39); h[1] ^= m[0];
    return h[0] ^ h[1];
}

extern "C" __global__ void kernel_entry(const unsigned char *msg, const int len, unsigned char *out) {
    __shared__ unsigned long long s[8];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    if (tid < 8) {
        s[tid] = 0;
    }
    // Removed __syncthreads() here

    unsigned long long block[16];
    for (int i = tid; i < len / 64; i += blockDim.x * gridDim.x) {
        for (int j = 0; j < 8; ++j) {
            s[j] ^= ((unsigned long long*)msg)[i * 8 + j];
        }
    }

    __syncthreads(); // Added back __syncthreads() here

    unsigned long long h[2] = {0};
    h[0] = 0x6a09e667f3bc79f4ULL;
    h[1] = 0xbb67ae8584caa73bULL;

    for (int i = 0; i < 8; ++i) {
        block[i * 2] = s[i];
        block[i * 2 + 1] = 0;
    }

    h[0] = blake2b_f(h, block, NULL);
    h[1] = blake2b_f(h, block, NULL);

    if (tid < 8) {
        ((unsigned long long*)out)[bid * 8 + tid] = h[tid];
    }
}
