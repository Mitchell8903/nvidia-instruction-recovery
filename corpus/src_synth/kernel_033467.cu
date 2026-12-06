// task: Generate 2048-bit random `unsigned long long` array using Mersenne Twister MT19937 (per block)
// injection_type: safe

#include <cuda_runtime.h>

__device__ unsigned long long mt19937(unsigned int seed, unsigned int n) {
    unsigned int mt[624];
    mt[0] = seed;
    for (int i = 1; i < 624; ++i)
        mt[i] = (1812433253UL * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & 0xFFFFFFFF;

    unsigned int y = mt[n];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9D2C5680UL;
    y ^= (y << 15) & 0xEFC60000UL;
    return y ^ (y >> 18);
}

extern "C" __global__ void kernel_entry(unsigned int* seeds, unsigned long long* out, int num_blocks, int block_size) {
    unsigned int seed = seeds[blockIdx.x];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        unsigned long long result = mt19937(seed + i * num_blocks, i);
        out[(blockIdx.x * block_size + threadIdx.x) * 2048 + i] = result;
    }
}
