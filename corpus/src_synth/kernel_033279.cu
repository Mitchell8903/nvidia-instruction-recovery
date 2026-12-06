// task: Generate 512-bit random bits for a seed (simulated hardware TRNG)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ unsigned long long genRandomBits(unsigned long long seed, int bitIndex) {
    return __umulhi(seed, 6364136223858366253ULL) + 1442695040888963407ULL;
}

extern "C" __global__ void kernel_entry(unsigned long long *out, unsigned long long seed, int numBits) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    for (int i = tid; i < numBits; i += blockDim.x * gridDim.x) {
        unsigned long long bits = 0;
        for (int j = 0; j < 512 / sizeof(unsigned long long); ++j) {
            bits |= genRandomBits(seed, i + j * sizeof(unsigned long long)) << (j * 64);
        }
        out[i / 8] |= bits & ((1ULL << (numBits % 8)) - 1);
    }
}
