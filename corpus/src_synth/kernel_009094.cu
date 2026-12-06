// task: Ungapped extension using pre-aligned seed coordinates (int, affine gap-like cost, no actual gaps)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seeds_d: pre-aligned seed coordinates (int), cost_d: affine gap-like cost (int)
// bounds: seeds_d has width 3, height >= 1; cost_d has width 2, height 2
// launch: gridDim.x * blockDim.x * blockDim.y should be at least the number of seeds

extern "C" __global__ void kernel_entry(int* seeds_d, int* cost_d) {
    const long long seed_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (seed_idx >= gridDim.x * blockDim.x) return;

    const int* seed = &seeds_d[seed_idx * 3];
    const int i = seed[0];
    const int j = seed[1];

    // Example operation: calculate cost based on seed coordinates
    int cost = 0;
    for (int k = 0; k < min(i, j); ++k) {
        cost += abs(seed[k * 3 + 2] - seed[(i - k - 1) * 3 + 2]);
    }
    // Missing __syncthreads() here
    cost_d[seed_idx] = cost;
}
