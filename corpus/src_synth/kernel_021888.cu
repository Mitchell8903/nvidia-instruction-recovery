// task: Perform a block-level sort of individuals by fitness using shared memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   individuals: pointer to an array of individuals, fitness: pointer to an array of fitness scores
// bounds: num_individuals is a multiple of blockDim.x, gridDim.x * blockDim.x <= max threads per block
// launch: launch with gridDim.x = 1, blockDim.x = number_of_individuals_per_block

extern "C" __global__ void kernel_entry(float* individuals, float* fitness) {
    extern __shared__ float s_fitness[];
    extern __shared__ float s_individuals[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < blockDim.x) {
        s_fitness[tid] = fitness[i];
        s_individuals[tid] = individuals[i];
    }
    __syncthreads();

    // Perform block-level sort using insertion sort
    for (int j = 1; j < blockDim.x; ++j) {
        int key_fit = s_fitness[j];
        float key_ind = s_individuals[j];
        int pos = j - 1;

        while (pos >= 0 && s_fitness[pos] > key_fit) {
            s_fitness[pos + 1] = s_fitness[pos];
            s_individuals[pos + 1] = s_individuals[pos];
            pos--;
        }
        // Inject WAW race by removing atomic guard
        s_fitness[pos + 1] = key_fit;
        s_individuals[pos + 1] = key_ind;
    }

    // Write sorted data back to global memory
    if (i < blockDim.x) {
        fitness[i] = s_fitness[tid];
        individuals[i] = s_individuals[tid];
    }
}
