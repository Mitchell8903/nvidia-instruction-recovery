// task: Generate random numbers using a high-quality Mersenne Twister (float).
// injection_type: war_data_race

#include <cuda_runtime.h>
#define N 1024

__device__ float gen_float(unsigned int seed) {
    // Mersenne Twister algorithm for generating random floats
    static const unsigned int w = 32;
    static const unsigned int n = 624;
    static const unsigned int m = 397;
    static const unsigned int r = 31;
    static const unsigned int a = 0x9908B0DFu;

    static const unsigned int u = 11;
    static const unsigned int s = 7;
    static const unsigned int b = 0x9D2C5680u;

    static const unsigned int t = 15;
    static const unsigned int c = 0xEFC60000u;

    static const unsigned int l = 18;
    static const unsigned int f = 1812433253u;

    static __shared__ unsigned int mt[625];
    static __shared__ unsigned int index;

    if (threadIdx.x == 0) {
        index = n + 1;
        unsigned int s = seed;
        for (int i = 0; i < n; ++i) {
            mt[i] = s;
            s = (s * 6364136223u + 1u) >> (w - 1);
        }
    }

    // Removed __syncthreads()
    unsigned int y = mt[index];
    index++;
    if (index >= n) {
        index = 0;
        unsigned int s = mt[0] & 0x80000000u | mt[1] & 0x7FFFFFFFu;
        for (int i = 0; i < n - 1; ++i) {
            y = mt[i];
            mt[i] = mt[(i + m) % n] ^ ((y >> r) | (s << (w - r)));
            s = (s * 6364136223u + 1u) >> (w - 1);
        }
    }

    y ^= (y >> u) & b;
    y ^= (y << s) & c;
    y ^= (y << t) & f;

    return y * (1.0f / 4294967296.0f);
}

extern "C" __global__ void kernel_entry(float *output, unsigned int seed, int num_threads) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_threads) {
        output[tid] = gen_float(seed + tid); // WAR vulnerability: read-before-write race
    }
}
