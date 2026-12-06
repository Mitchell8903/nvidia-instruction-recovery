// task: BFS on weighted graph storing edge indices in frontier (int edge_indices)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   edge_indices: int*, edges: float*, frontier: int*, num_nodes: int, num_edges: int
// bounds: num_nodes > 0, num_edges > 0, edge_indices[i] within [0, num_edges)
// launch: grid size = (num_nodes + block_size - 1) / block_size, block size = any positive integer

__device__ float compute_distance(float current_dist, float new_dist) {
    return fmin(current_dist, new_dist);
}

extern "C" __global__ void kernel_entry(int* edge_indices, float* edges, int* frontier, int num_nodes, int num_edges) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes) return;

    __shared__ float distances[128];
    distances[threadIdx.x] = (threadIdx.x == 0) ? 0.0f : INFINITY;
    // Removed the synchronization barrier here
    for (int i = 0; i < frontier[node_id]; ++i) {
        int edge_idx = edge_indices[num_nodes * node_id + i];
        if (edge_idx >= num_edges) continue;

        int neighbor = edges[2 * edge_idx] == node_id ? (int)edges[2 * edge_idx + 1] : (int)edges[2 * edge_idx];
        float weight = edges[2 * edge_idx];

        distances[threadIdx.x] = compute_distance(distances[threadIdx.x], distances[node_id] + weight);
    }
    // The write to frontier[node_id] is now before the read
    frontier[node_id] = 0;
    for (int i = 1; i < blockDim.x; ++i) {
        if (threadIdx.x + i < blockDim.x) {
            frontier[node_id] += distances[threadIdx.x + i];
        }
    }
}
