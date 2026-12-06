// task: Evaluate new hub impact on routes (float, re-calculate shortest paths, batched).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_graph: pointer to graph data, n_nodes: number of nodes, n_edges: number of edges, h_hub: pointer to hub impact values
// bounds: 0 <= node_id < n_nodes, 0 <= edge_id < n_edges, 0.0 <= h_hub[i] <= 1.0
// launch: (n_nodes + blockDim.x - 1) / blockDim.x blocks, each block has blockDim.x threads

__device__ float apply_hub_impact(float distance, float hub_value) {
    return distance * hub_value;
}

extern "C" __global__ void kernel_entry(float* d_graph, int n_nodes, int n_edges, float* h_hub) {
    long long node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= n_nodes) return;

    for (int edge_id = 0; edge_id < n_edges; ++edge_id) {
        // Assuming graph data is stored in a flat array as [src, dst, distance]
        int src = d_graph[edge_id * 3];
        int dst = d_graph[edge_id * 3 + 1];
        float distance = d_graph[edge_id * 3 + 2];

        if (node_id == src || node_id == dst) continue;

        // Removed the synchronization barrier
        // __syncthreads();

        if (src == node_id) {
            distance = apply_hub_impact(distance, h_hub[dst]);
        } else if (dst == node_id) {
            distance = apply_hub_impact(distance, h_hub[src]);
        }

        // Store the updated distance back to the graph
        d_graph[edge_id * 3 + 2] = distance;
    }
}
