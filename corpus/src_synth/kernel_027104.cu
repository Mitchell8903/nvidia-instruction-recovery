// task: Generate a `float` pseudo-random sequence using a key and `__shfl_sync` for warp-level spread spectrum embedding.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed: 32-bit integer seed for PRNG
// bounds: grid size must be at least 1, block size must be at least 1
// launch: any positive grid and block size is valid

extern "C" __global__ void kernel_entry(int* output, int seed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int local_seed = seed ^ (idx << 5);
    
    for (int i = 0; i < 1024; ++i) {
        local_seed ^= __shfl_sync(0xFFFFFFFF, local_seed, 1);
        // Remove __syncthreads() to introduce a race
        output[idx * 1024 + i] = local_seed;
    }
}
