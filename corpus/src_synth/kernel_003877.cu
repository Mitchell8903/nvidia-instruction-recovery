// task: Closeness centrality for unweighted graphs (float centrality)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   graph_edges: pointer to the edges of the graph in format (src, dst)
// bounds: each edge is a pair of integers (source, destination), where 0 <= src < num_nodes and 0 <= dst < num_nodes
// launch: 1D block, grid-stride loop

extern "C" __global__ void kernel_entry(int* graph_edges, int edges_count, float* centrality, int num_nodes) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    // Initialize centrality
    centrality[node] = 0.0f;

    // Grid-stride loop over edges
    for (int i = node; i < edges_count; i += gridDim.x * blockDim.x) {
        int src = graph_edges[i * 2];
        int dst = graph_edges[i * 2 + 1];

        if (src == node) {
            centrality[node] += 1.0f;
        }
    }

    // Swap the order of read and write to introduce WAR
}
