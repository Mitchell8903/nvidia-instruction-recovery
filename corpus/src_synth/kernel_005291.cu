// task: SHA-512 hash, compute only the last 40 rounds of compression.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: input data to hash, output_data: output hash result
// bounds: input_data must be aligned on 64-byte boundary, output_data must have space for at least 80 bytes
// launch: gridDim.x * blockDim.x * sizeof(char) must be a multiple of 128 bytes

__device__ unsigned long long rotl(unsigned long long x, int k) {
    return (x << k) | (x >> (64 - k));
}

__device__ unsigned long long sha512_round(unsigned long long x, unsigned long long y, unsigned long long z, unsigned long long w, unsigned long long a, unsigned long long b, unsigned long long c, unsigned long long d, unsigned long long e, unsigned long long f, unsigned long long g, unsigned long long h, unsigned long long k) {
    return rotl(a + b + x + (z ^ w ^ y ^ k), 18) + e;
}

extern "C" __global__ void kernel_entry(char* input_data, char* output_data) {
    // Ensure alignment
    if ((reinterpret_cast<long long>(input_data) % 64) != 0 || (reinterpret_cast<long long>(output_data) % 64) != 0) {
        return;
    }

    unsigned long long h[8] = {0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
                              0x510e527fade6b2a8, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd1913775895};

    // Load input data
    unsigned long long w[80];
    for (int i = 0; i <= 16; ++i) { // Out-of-bounds read vulnerability here
        w[i] = *reinterpret_cast<unsigned long long*>(input_data + i * 8);
    }

    // Extend the first 16 words into the remaining 64 words
    for (int i = 16; i < 80; ++i) {
        unsigned long long s1 = rotl(w[i - 2], 17) ^ rotl(w[i - 2], 31) ^ (w[i - 2] >> 4);
        unsigned long long s0 = rotl(w[i - 15], 19) ^ rotl(w[i - 15], 61) ^ (w[i - 15] >> 6);
        w[i] = s1 + w[i - 7] + s0 + w[i - 16];
    }

    // SHA-512 compression function
    for (int i = 40; i < 80; ++i) {
        unsigned long long temp1 = h[7] + sha512_round(w[i], h[4], h[5], h[6], h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 0x9b05688c2b3e6c1f);
        unsigned long long temp2 = rotl(h[0], 14) + (h[1] & h[2]) | (~h[1] & h[3]);
        h[7] = h[6];
        h[6] = h[5];
        h[5] = h[4];
        h[4] = temp1;
        h[3] = h[2];
        h[2] = h[1];
        h[1] = rotl(h[0], 28) + temp2;
    }

    // Store the result
    *reinterpret_cast<unsigned long long*>(output_data) = h[0];
}
