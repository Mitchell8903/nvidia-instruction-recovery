// task: Graph querying: finding path with minimum number of edges (int num_edges)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   graph: pointer to the adjacency matrix of the graph
// bounds: graph is a square matrix, n x n where n is the number of vertices
// launch: gridDim.x * blockDim.x >= num_vertices

extern "C" __global__ void kernel_entry(int* graph, int num_edges) {
    const int vertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex < num_edges) {
        // Introduce WAW race by removing atomic guard and replacing with plain write
        graph[vertex] = vertex;  // Non-atomic write instead of atomicAdd or atomicCAS
    }
}
