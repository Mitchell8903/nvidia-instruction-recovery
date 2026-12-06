// task: Compute scrypt's V-function (pseudo-random function for memory access)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: input data pointer, n: number of blocks, r: number of rounds, p: parallelism
// bounds: x is aligned to 64 bytes, n > 0, r >= 1, p > 0
// launch: (n * p) threads per block, at least one block

__device__ unsigned int xorshift32(unsigned int x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

extern "C" __global__ void kernel_entry(const char *x, char *out, long long n, long long r, long long p) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n * p) return;

    unsigned int seed = *(unsigned int *)(&x[tid * 32]);
    for (long long i = 0; i < r; ++i) {
        seed = xorshift32(seed);
        const long long idx = ((seed >> 16) & 0xFFFF) % n;
        unsigned int blockSeed = *(unsigned int *)(&x[idx * 32]);
        for (long long j = 0; j < 32; ++j) {
            out[tid * 32 + j] ^= x[(blockSeed >> (31 - j)) & 0xFF];
        }
    }
}
