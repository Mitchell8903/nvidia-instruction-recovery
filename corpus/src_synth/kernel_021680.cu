// task: Apply uniform crossover to int populations with dynamic gene length.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pop: population of integers
// bounds: pop is a 2D array with dimensions (num_parents, gene_length)
// launch: grid size = (1, num_parents), block size = (gene_length)

__device__ int clamp(int value, int min_val, int max_val) {
    return max(min(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(int* pop, int num_parents, int gene_length) {
    int parent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (parent_idx >= num_parents) return;

    for (int i = 0; i < gene_length; ++i) {
        int parent1 = clamp(parent_idx * gene_length + i, 0, num_parents * gene_length - 1);
        int parent2 = clamp((parent_idx + 1) % num_parents * gene_length + i, 0, num_parents * gene_length - 1);
        pop[parent2] = pop[parent1]; // Swap read and write
    }
}
