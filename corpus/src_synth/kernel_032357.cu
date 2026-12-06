// task: Identify single points of failure (int, graph traversal, BFS/DFS from each node).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* graph, int* distances, char* visited, int nNodes) {
    const int nodeId = blockIdx.x * blockDim.x + threadIdx.x;
    if (nodeId >= nNodes) return;

    // Initialize distance and mark as visited
    distances[nodeId] = INT_MAX;
    visited[nodeId] = 1;

    // BFS traversal from the current node
    for (int level = 0; level < nNodes; ++level) {
        __syncthreads();
        if (visited[nodeId]) {
            int offset = nodeId * nNodes;
            for (int neighbor = 0; neighbor < nNodes; ++neighbor) {
                const int edge = offset + neighbor;
                if (graph[edge] == 1 && visited[neighbor] == 0) {
                    distances[neighbor] = distances[nodeId] + 1;
                    visited[neighbor] = 1;
                }
            }
        } else {
            __syncthreads();
        }
    }
}
