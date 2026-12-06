// task: BFS level update for unweighted graph (int levels)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_graph: input adjacency matrix, d_levels: input/output level array
// bounds: grid size matches number of nodes, block size fits within a node's neighbors
// launch: each thread processes one node and its neighbors

extern "C" __global__ void kernel_entry(int* d_graph, int* d_levels) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_nodes = gridDim.x * blockDim.x;

    if (node >= n_nodes) return;

    extern __shared__ int shared_neighbors[];

    // Load neighbors into shared memory
    int neighbor_count = 0;
    for (int offset = node; offset <= n_nodes; offset += n_nodes) {  // Out-of-bounds READ here
        if (d_graph[node + offset] != -1) {
            shared_neighbors[neighbor_count++] = d_graph[node + offset];
        }
    }

    // Synchronize to ensure all neighbors are loaded
    __syncthreads();

    // Update levels for neighbors
    for (int i = 0; i < neighbor_count; ++i) {
        const int neighbor = shared_neighbors[i];
        if (d_levels[neighbor] == -1) {
            d_levels[neighbor] = d_levels[node] + 1;
        }
    }

    __syncthreads();
}
