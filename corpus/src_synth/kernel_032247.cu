// task: Calculate network connectivity for resilience (int, connected components, BFS).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   num_nodes: number of nodes in the graph
// bounds: num_nodes >= 0
// launch: grid size = ceil(num_nodes / blockDim.x), block size = any positive value
extern "C" __global__ void kernel_entry(int* graph, int* visited, int num_nodes) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes) return;

    visited[node_id] = 1; // Initialize as visited

    for (int offset = 0; offset < num_nodes; ++offset) {
        const int neighbor = graph[node_id * num_nodes + offset];
        if (neighbor == -1) break; // End of adjacency list
        if (visited[neighbor + 1] != 1) { // Out-of-bounds read
            visited[neighbor + 1] = 1;
        }
    }
}
