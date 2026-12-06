// task: Subgraph Isomorphism: edge existence check (bool edge_exists)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   adj_matrix: pointer to adjacency matrix of size VxV, graph_size: number of vertices in the graph
// bounds: V must be a positive integer, adj_matrix points to a valid VxV array of bools
// launch: gridDim.x = blockDim.x = 1, blockDim.y = blockDim.z = 1

__device__ bool edge_exists(const bool* adj_matrix, int v) {
    return adj_matrix[v];
}

extern "C" __global__ void kernel_entry(bool* result, const bool* adj_matrix, int graph_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= graph_size) {  // Modify this line to introduce out-of-bounds write
        result[idx] = edge_exists(adj_matrix + idx, graph_size);
    }
}
