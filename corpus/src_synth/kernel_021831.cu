// task: Initialize pheromone trails using texture memory for graph structure.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pheromones: output array of pheromone trails, float*
// bounds: gridDim.x * blockDim.x == number of nodes in the graph
// launch: 1D block and grid size as a function of the number of nodes

extern "C" __global__ void kernel_entry(float* pheromones) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize pheromone trails to 1.0 for each node
    if (node_id <= gridDim.x * blockDim.x) { // Out-of-bounds read due to off-by-one error
        pheromones[node_id] = 1.0f;
    }
}
