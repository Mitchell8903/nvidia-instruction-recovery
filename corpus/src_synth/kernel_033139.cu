// task: Generate 256-bit random integer using XORSHIFT1024* (per block, shared state)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   out: pointer to output buffer
// bounds: blockDim.x must be power of 2, blockDim.y * blockDim.z <= 1024
// launch: one block per SM

__device__ unsigned long long xorshift1024_star(unsigned long long s[16]) {
    static const unsigned long long M = (1ULL << 40) - (1ULL << 5);
    unsigned long long x = s[(s[0] >> 7) & 15];
    unsigned long long y = s[(x ^ s[14]) & 15];
    unsigned long long z = s[(y ^ s[2]) & 15];
    unsigned long long t = x ^ (x << 9);
    s[s[0]++ & 15] ^= x ^ (t ^ (t >> 13));
    y = y ^ (y << 17) ^ (s[(y + z) & 15] << 46);
    return (y + z) * M;
}

extern "C" __global__ void kernel_entry(unsigned long long* out) {
    extern __shared__ unsigned long long s[];
    int tid = threadIdx.x;
    if (tid == 0) {
        for (int i = 1; i < 16; ++i) {
            s[i] = xorshift1024_star(s);
        }
    }
    // Removed the __syncthreads() here

    unsigned long long result = xorshift1024_star(s); // Read
    s[0] = result; // Write, before the read was synchronized

    if (tid < 8) {
        out[blockIdx.x * blockDim.x / 32 + tid] = s[0];
    }
}
