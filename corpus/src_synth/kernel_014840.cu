// task: Generate uniform float numbers (LCG) with optimized modulo operations for large numbers.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed value for LCG, num_samples: number of samples to generate
// bounds: seed must be non-zero, num_samples > 0
// launch: grid stride loop, block size does not affect output

extern "C" __global__ void kernel_entry(int* out, unsigned long long seed, int num_samples) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_samples) return;

    unsigned long long a = 1664525ULL; // LCG multiplier
    unsigned long long c = 1013904223ULL; // LCG increment
    unsigned long long m = 4294967296ULL; // LCG modulus

    // Compute the sequence value using LCG formula
    out[tid] = (a * seed + c) % m;

    // Normalize to [0, 1)
    float scale = 1.0f / static_cast<float>(m);
    out[tid] *= scale;
}

__device__ float normalize(unsigned long long value, unsigned long long modulus) {
    return static_cast<float>(value * 1.0 / modulus);
}
