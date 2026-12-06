// task: Disconnect invalid edges in PRM roadmap due to new obstacle (sparse matrix update).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* roadmap, int* edges, char* obstacles, int num_nodes, int num_edges) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    for (int i = 0; i < num_edges; ++i) {
        int src = edges[i * 2];
        int dest = edges[i * 2 + 1];

        // Ensure indices are within bounds
        if (src < 0 || src >= num_nodes || dest < 0 || dest >= num_nodes) continue;

        // Check if either node is occupied by an obstacle
        if (obstacles[src] == 1 || obstacles[dest] == 1) {
            roadmap[i] = 0; // Disconnect the edge
        }
    }

    // Out-of-bounds write: write to one past the allocated range in a loop
    roadmap[num_edges] = 1;
}
