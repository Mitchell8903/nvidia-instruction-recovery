// task: Perform block-level mutation of float individuals using `cooperative_groups`.
// injection_type: waw_data_race

#include <cuda_runtime.h>
#include <cooperative_groups.h>

// args:   population[population_size]: input/output array of individuals, each represented by a single float
// bounds: 0 <= index < population_size
// launch: population_size must be a multiple of block size

extern "C" __global__ void kernel_entry(float* population, int population_size) {
    cooperative_groups::thread_block cta = cooperative_groups::this_thread_block();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= population_size) return;

    // Block-level mutation
    float current_value = population[idx];
    float mutated_value = current_value * 1.01f; // Example mutation: scale by 1.01

    __shared__ float shared_population[256]; // Shared memory for block data (adjust size as needed)
    shared_population[threadIdx.x] = current_value;
    __syncthreads();

    // Perform some operations on the shared data (example: calculate mean)
    float sum = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        sum += shared_population[i];
    }
    __syncthreads();
    float block_mean = sum / blockDim.x;

    // Apply mutation using the block mean
    mutated_value *= block_mean * 1.02f; // Example additional mutation: scale by block mean and another factor

    // WAW race injection
    population[idx] = mutated_value; // Replace atomicAdd with a plain write
}
