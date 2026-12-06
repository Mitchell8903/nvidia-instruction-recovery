// task: Generate uniform unsigned long long numbers (Xoroshiro128+) per thread to global memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ unsigned long long xoroshiro128_plus(unsigned long long s0, unsigned long long s1) {
    unsigned long long result = s0 + s1;
    s1 ^= s0;
    s0 = (s0 << 55) | (s0 >> 9);
    s1 = (s1 << 37) | (s1 >> 25);
    return result;
}

extern "C" __global__ void kernel_entry(unsigned long long seed0, unsigned long long seed1, unsigned long long* output) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    output[tid] = xoroshiro128_plus(seed0, seed1); // Removed the if (tid < gridDim.x * blockDim.x) guard
}
