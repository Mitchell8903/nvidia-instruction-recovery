// task: BFS on edge list representation (int distances)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: starting node, dists: distance array, edges: edge list, num_edges: number of edges in the graph, max_dist: maximum possible distance
// bounds: src is a valid node index, dists and edges are properly allocated and accessible, num_edges <= max(grid.x * grid.y * blockDim.x * blockDim.y)
// launch: 1D block with size equal to or less than the number of nodes

__device__ void process_node(int node, int* dists, const int* edges, int num_edges) {
    for (int i = 0; i < num_edges; ++i) {
        if (edges[i] == node) {
            int neighbor = edges[i + 1];
            // Removed __syncthreads() here
            if (dists[neighbor] > dists[node] + 1) {
                dists[neighbor] = dists[node] + 1;
                __syncthreads();
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int src, int* dists, const int* edges, int num_edges) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node < num_edges / 2) { // Assuming edges are stored as pairs
        process_node(node, dists, edges, num_edges);
    }
}
