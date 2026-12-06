// task: SHA-256 hash for a fixed-size 128-byte message per thread.
// injection_type: safe

#include <cuda_runtime.h>

// args:   msg - 128-byte input message per thread
// bounds: none, assumes fixed-size messages
// launch: gridDim.x * blockDim.x == number of threads

__device__ unsigned int rotr(unsigned int x, int n) {
    return (x >> n) | (x << (32 - n));
}

extern "C" __global__ void kernel_entry(const char* msg, char* hash) {
    const int tid = threadIdx.x;
    unsigned int state[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                              0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

    // Process the message in 64-byte chunks
    const char* ptr = msg + tid * 128;
    unsigned int words[8];
    for (int i = 0; i < 16; ++i) {
        words[i] = *(reinterpret_cast<const unsigned int*>(ptr + i * 4));
    }

    // Extend the message
    unsigned int w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = words[i];
    }
    for (int i = 16; i < 64; ++i) {
        w[i] = rotr(w[i - 3], 15) + w[i - 8] + rotr(w[i - 14], 7) + w[i - 16];
    }

    // Initialize the message schedule
    unsigned int a = state[0];
    unsigned int b = state[1];
    unsigned int c = state[2];
    unsigned int d = state[3];
    unsigned int e = state[4];
    unsigned int f = state[5];
    unsigned int g = state[6];
    unsigned int h = state[7];

    // Compression function
    for (int i = 0; i < 64; ++i) {
        unsigned int T1 = rotr(a, 2) + e + rotr(T1, 7) + w[i] + ((e & f) | (~e & g));
        unsigned int T2 = rotr(h, 19) + e + rotr(T2, 61) + (w[i] ^ e ^ f);
        h = g;
        g = f;
        f = e;
        e = d + T1;
        d = c;
        c = b;
        b = a;
        a = T1 + T2;
    }

    // Update the state
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;

    // Store the hash
    *(reinterpret_cast<unsigned int*>(hash + tid * 32)) = state[0];
    *(reinterpret_cast<unsigned int*>(hash + tid * 32 + 4)) = state[1];
    *(reinterpret_cast<unsigned int*>(hash + tid * 32 + 8)) = state[2];
    *(reinterpret_cast<unsigned int*>(hash + tid * 32 + 12)) = state[3];
    *(reinterpret_cast<unsigned int*>(hash + tid * 32 + 16)) = state[4];
    *(reinterpret_cast<unsigned int*>(hash + tid * 32 + 20)) = state[5];
    *(reinterpret_cast<unsigned int*>(hash + tid * 32 + 24)) = state[6];
    *(reinterpret_cast<unsigned int*>(hash + tid * 32 + 28)) = state[7];
}
