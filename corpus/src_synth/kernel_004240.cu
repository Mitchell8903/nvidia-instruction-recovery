// task: Batched Betweenness Centrality dependency accumulation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   distances: input distance matrix, nodes: number of nodes in the graph
// bounds: distances is a square matrix with dimensions nodes x nodes
// launch: 1 block, grid size is (nodes / blockDim.x + 1)

__device__ float accumulate_dependency(float* distances, int node, int other) {
    return distances[node * other] + distances[other * node];
}

extern "C" __global__ void kernel_entry(float* distances, int nodes) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= nodes) {
        return;
    }
    
    for (int col = 0; col <= nodes; ++col) { // <-- Change from < to <=
        if (col == row) continue;
        
        float dependency = accumulate_dependency(distances, row, col);
        distances[row * nodes + col] = dependency; // <-- Original index
        distances[col * nodes + row] = dependency; // <-- Original index
    }
}
