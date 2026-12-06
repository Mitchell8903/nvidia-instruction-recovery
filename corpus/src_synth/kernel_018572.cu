// task: Generate random dropout mask (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, float p_drop, unsigned long long seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Initialize random number generator
    unsigned long long x = seed + idx;
    x = (x ^ 61) ^ (x >> 23);
    x = x * 268589417UL;
    x = x ^ (x >> 23);

    // Generate a random number and apply dropout mask
    float rand_val = static_cast<float>(x) / 0xFFFFFFFFFFFFFUL;

    // Missing __syncthreads() barrier here
    output[idx] = (rand_val < p_drop) ? 0.0f : 1.0f / p_drop;
}
