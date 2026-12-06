// task: Generate standard uniform random numbers using LCG method for a batch (int).
// injection_type: raw_data_race

#include <cuda_runtime.h>
#define A 1664525
#define C 1013904223

extern "C" __global__ void kernel_entry(long long seed, int *out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    out[idx] = static_cast<int>((A * seed + C) % 0x7FFFFFFF);
    // Removed __syncthreads() to introduce the race
    seed = out[idx];
}
