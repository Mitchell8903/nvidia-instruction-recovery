// task: SHA-256 hash for a fixed-size 64-byte message per thread.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   message: input 64-byte message per thread
// bounds: none (assumes exactly 64 bytes of valid data in each block)
// launch: one block per thread, grid size determined by number of threads

__device__ unsigned int rol(unsigned int x, unsigned int n) {
    return (x << n) | (x >> (32 - n));
}

__device__ __forceinline__ void sha256_transform(__shared__ unsigned int w[64], unsigned int h[8]) {
    for (int i = 16; i < 64; ++i) {
        unsigned int s0 = rol(w[i-15], 7) ^ rol(w[i-15], 18) ^ (w[i-15] >> 3);
        unsigned int s1 = rol(w[i-2], 17) ^ rol(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }

    for (int a = 0; a < 8; ++a) {
        unsigned int e0 = rol(h[a], 2) ^ rol(h[a], 13) ^ rol(h[a], 22);
        unsigned int ch = (h[a] & h[a+1]) ^ (~h[a] & h[a+2]);
        unsigned int temp1 = h[7] + e0 + ch + 0x9e3779b9 + w[0];
        unsigned int e1 = rol(h[a+4], 6) ^ rol(h[a+4], 11) ^ rol(h[a+4], 25);
        unsigned int maj = (h[a+4] & h[a+5]) ^ (h[a+5] & h[a+6]) ^ (h[a+6] & h[a+4]);
        unsigned int temp2 = temp1 + e1 + maj;

        h[7] = h[6];
        h[6] = h[5];
        h[5] = h[4];
        h[4] = h[3] + temp2;
        h[3] = h[2];
        h[2] = h[1];
        h[1] = h[0];
        h[0] = temp1 + temp2;
    }
}

extern "C" __global__ void kernel_entry(char *messages, unsigned int *hashes) {
    const int tid = threadIdx.x;
    __shared__ unsigned int w[64], h[8];

    // Load message into shared memory
    for (int i = 0; i < 16; ++i) {
        w[i] = ((unsigned int *)messages)[tid * 16 + i];
    }
    for (int i = 16; i < 64; ++i) {
        w[i] = 0;
    }

    // Initialize hash values
    unsigned int h_initial[8] = { 
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };
    for (int i = 0; i < 8; ++i) {
        h[i] = h_initial[i];
    }

    // Perform SHA-256 transformation
    sha256_transform(w, h);

    // Store result in global memory
    hashes[tid] = h[0];
}
