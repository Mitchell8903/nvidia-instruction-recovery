// task: SHA-512 hash, Merkle tree leaf node (hash single data block).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input data block, length: length of data block in bytes
// bounds: data pointer is valid for at least length bytes
// launch: grid-stride loop, each thread processes one byte

__device__ __forceinline__
unsigned long long rotl(unsigned long long x, int k) {
    return (x << k) | (x >> (64 - k));
}

__device__ __forceinline__
unsigned long long big_sigma0(unsigned long long x) {
    return rotl(x, 28) ^ rotl(x, 34) ^ rotl(x, 39);
}

__device__ __forceinline__
unsigned long long big_sigma1(unsigned long long x) {
    return rotl(x, 14) ^ rotl(x, 18) ^ rotl(x, 41);
}

__device__ __forceinline__
unsigned long long little_sigma0(unsigned long long x) {
    return rotl(x, 1) ^ rotl(x, 8) ^ (x >> 7);
}

__device__ __forceinline__
unsigned long long little_sigma1(unsigned long long x) {
    return rotl(x, 19) ^ rotl(x, 61) ^ (x >> 6);
}

__device__ __forceinline__
unsigned long long ch(unsigned long long x, unsigned long long y, unsigned long long z) {
    return (x & y) ^ ((~x) & z);
}

__device__ __forceinline__
unsigned long long maj(unsigned long long x, unsigned long long y, unsigned long long z) {
    return (x & y) ^ (x & z) ^ (y & z);
}

extern "C" __global__ void kernel_entry(const char *data, int length, unsigned long long *result) {
    extern __shared__ unsigned long long s[];

    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;

    if (i < length) {
        s[tid] = data[i];
    } else {
        s[tid] = 0;
    }
    __syncthreads();

    // Simplified SHA-512 hash computation for a single block
    unsigned long long h[8] = { /* initial values */ };
    unsigned long long k[80] = { /* constants */ };

    for (int i = 0; i < 80; ++i) {
        int t;
        if (i < 16) {
            t = s[i];
        } else {
            t = little_sigma1(s[i - 2]) + s[i - 7] + little_sigma0(s[i - 15]) + s[i - 16];
        }
        unsigned long long w[80];
        for (int j = 0; j < 16; ++j) {
            w[j] = s[j];
        }
        for (int j = 16; j < 80; ++j) {
            w[j] = big_sigma1(w[j - 3]) + w[j - 10] + big_sigma0(w[j - 15]) + w[j - 20];
        }
        unsigned long long a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], h_ = h[7];
        for (int j = 0; j < 80; ++j) {
            unsigned long long t1 = h_ + big_sigma1(e) + ch(e, f, g) + k[j] + w[j];
            unsigned long long t2 = big_sigma0(a) + maj(a, b, c);
            h_ = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        // WAW data race vulnerability
        h[0] += a;  // Original line
        // s[tid] += a;  // Introduce a non-atomic write to the same address without coordination
    }

    if (tid == 0) {
        result[blockIdx.x] = h[0];
    }
}
