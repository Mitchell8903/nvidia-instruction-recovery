// task: SHA-1 hash for a fixed-size 64-byte message per thread.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* msg, char* hash) {
    const int msgSize = 64;
    const int hashSize = 20;

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= gridDim.x * blockDim.x) return;

    // Initialize SHA-1 state
    unsigned int h[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0};

    // Process message in chunks of 512 bits (64 bytes)
    for (int i = tid; i < msgSize; i += blockDim.x * gridDim.x) {
        unsigned int w[80];
        memcpy(w, &msg[i], sizeof(unsigned int));

        // Extend the first 16 words into the remaining 48 words w[16..79] of the message schedule array
        for (int t = 16; t < 80; t++) {
            w[t] = ((w[t-3] ^ w[t-8] ^ w[t-14] ^ w[t-16]) << 1) | (w[t-3] >> 31);
        }

        // Initialize working variables a, b, c, d, e
        unsigned int a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];

        // SHA-1 main loop
        for (int t = 0; t < 80; t++) {
            unsigned int f;
            if (t < 20) {
                f = (b & c) | ((~b) & d);
            } else if (t < 40) {
                f = b ^ c ^ d;
            } else if (t < 60) {
                f = (b & c) | (b & d) | (c & d);
            } else {
                f = b ^ c ^ d;
            }
            unsigned int k;
            if (t < 20) {
                k = 0x5A827999;
            } else if (t < 40) {
                k = 0x6ED9EBA1;
            } else if (t < 60) {
                k = 0x8F1BBCDC;
            } else {
                k = 0xCA62C1D6;
            }
            unsigned int temp = ((a << 5) | (a >> 27)) + f + e + k + w[t];
            e = d;
            d = c;
            c = ((b << 30) | (b >> 2)) & 0xFFFFFFFF;
            b = a;
            a = temp;
        }

        // Add this chunk's hash to result
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
    }

    // Store the final hash in global memory
    long long hashOffset = tid * hashSize / sizeof(unsigned int);
    for (int i = 0; i < hashSize / sizeof(unsigned int); ++i) {
        ((unsigned int*)&hash[hashOffset])[i] = h[i];
    }
}
