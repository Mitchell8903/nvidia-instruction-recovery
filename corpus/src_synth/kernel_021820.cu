// task: Perform DE/best/1 mutation for int population.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ inline int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(
    int* population,
    const int* parents,
    const float* mutation_rates,
    int pop_size,
    int parent_id
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < pop_size) {
        int parent_idx = parents[idx];
        for (int i = 0; i < sizeof(parent_id); ++i) { // Assuming parent_id is a single byte for simplicity
            int offset = i * sizeof(int);
            __syncthreads(); // Removed from here
            population[idx * sizeof(int) + offset] = clamp(
                parent_idx * mutation_rates[i] + population[parent_idx * sizeof(int) + offset],
                INT_MIN,
                INT_MAX
            );
        }
    }
}
