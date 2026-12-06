// task: Initialize int population for graph coloring with random assignments.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   num_nodes - number of nodes in the graph
// bounds: num_nodes > 0
// launch: grid-stride loop, one thread per node

__device__ int get_random_color(int seed) {
    return seed % 3; // Example color range [0, 2]
}

extern "C" __global__ void kernel_entry(int* population, int num_nodes, unsigned int seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_nodes) {
        int color = get_random_color(seed + idx);
        population[idx] = color; // Removed __syncthreads()
    }
}
