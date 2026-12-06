// task: Graph traversal: generic DFS-like visited status (bool visited)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   graph: pointer to adjacency list
// bounds: graph is well-formed with valid indices and sizes
// launch: grid-stride loop, each thread traverses a node

__device__ bool dfs_visit(const int* graph, const int node, bool* visited) {
    if (visited[node]) return false;
    visited[node] = true;

    for (int offset = 0; ; offset += 4) {
        int neighbors[4];
        int count = 0;

        // Load up to 4 neighbors
        for (int i = 0; i < 4 && node + offset + i < graph[node]; ++i, ++count) {
            neighbors[i] = graph[node + 1 + offset + i];
        }

        __syncthreads();

        // Check if there are any unvisited neighbors and visit them
        for (int i = 0; i < count; ++i) {
            if (!visited[neighbors[i]] && !dfs_visit(graph, neighbors[i], visited)) {
                return false;
            }
        }

        __syncthreads();
    }

    return true;
}

extern "C" __global__ void kernel_entry(const int* graph, const int num_nodes, bool* visited) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node >= num_nodes) return;

    dfs_visit(graph, node, visited);
}
