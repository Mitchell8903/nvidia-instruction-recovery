// task: Evaluate float fitness on a batch of individuals using shared memory tiling.
// injection_type: oob_read

#include <cuda_runtime.h>

#define TILE_WIDTH 16

__device__ float compute_fitness(float a, float b) {
    return (a - b) * (a - b);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ fitness,
    int num_individuals
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int total_threads = blockDim.x * gridDim.x;

    __shared__ float s_a[TILE_WIDTH];
    __shared__ float s_b[TILE_WIDTH];

    for (long long i = (long long)tid + (long long)bid * blockDim.x; i < num_individuals; i += total_threads) {
        if (i <= num_individuals) { // Injected oob_read vulnerability
            s_a[tid] = a[i];
            s_b[tid] = b[i];
        }
        __syncthreads();

        fitness[i] = compute_fitness(s_a[tid], s_b[tid]);
    }
}
