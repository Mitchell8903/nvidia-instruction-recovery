// task: Apply a global seed for random number generation per block (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: int, global_seed_offset: int
// bounds: seed >= 0, grid size is positive, block size is positive
// launch: one block per thread

extern "C" __global__ void kernel_entry(int *output, const int *input, int seed, int global_seed_offset) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    long long local_seed = static_cast<long long>(seed) + __mul24(blockIdx.x, blockDim.x) + threadIdx.x + global_seed_offset;
    // Ensure local_seed is non-negative
    if (local_seed < 0) local_seed += static_cast<long long>(1LL << 31);

    // Simple linear congruential generator for demonstration
    const int a = 1664525;
    const int c = 1013904223;
    const int m = 1LL << 31;

    local_seed = (a * local_seed + c) % m;
    output[idx] = static_cast<int>(local_seed);
}
