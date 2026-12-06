// task: BFS for directed graph, processing outgoing edges (int levels)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_adjList: adjacency list of the graph, d_levels: output levels for each node, startNode: starting node for BFS
// bounds: nNodes: number of nodes in the graph
// launch: gridDim.x * blockDim.x must be at least nNodes
extern "C" __global__ void kernel_entry(int* d_adjList, int* d_levels, int startNode, int nNodes) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nNodes) return;

    // Initialize the level for the starting node
    if (node == startNode) {
        d_levels[node] = 0;
    } else {
        d_levels[node] = -1; // Unvisited nodes set to -1
    }

    __syncthreads();

    // BFS algorithm using grid-stride loop
    int level = 0;
    bool changed;
    do {
        changed = false;
        for (int i = node; i < nNodes; i += blockDim.x * gridDim.x) {
            if (d_levels[i] == level) {
                int adjIndex = d_adjList[i];
                while (adjIndex != -1) {
                    int neighbor = d_adjList[adjIndex++];
                    if (threadIdx.x % 2 == 0 && d_levels[neighbor] == -1) { // Check for unvisited neighbors
                        d_levels[neighbor] = level + 1;
                        changed = true;
                    }
                }
            }
        }
        __syncthreads();
        level++;
    } while (changed);
}
