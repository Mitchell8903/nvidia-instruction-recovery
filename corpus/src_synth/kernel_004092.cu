// task: Weighted Degree Centrality for float edge weights
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_degrees: input array of degrees, out_centralities: output array of centrality scores, num_nodes: number of nodes
// bounds: in_degrees and out_centralities are at least num_nodes elements long
// launch: gridDim.x * blockDim.x >= num_nodes

__device__ float calculate_weighted_degree(float weight) {
    return weight > 0.0f ? weight : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* in_degrees, float* out_centralities, int num_nodes, const float* edge_weights) {
    long long node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes) return;

    float centrality = 0.0f;
    for (long long neighbor_id = 0; neighbor_id < num_nodes; ++neighbor_id) {
        if (neighbor_id != node_id) {
            long long edge_index = node_id * num_nodes + neighbor_id;
            centrality += calculate_weighted_degree(edge_weights[edge_index]);
        }
    }

    out_centralities[node_id] = centrality / in_degrees[node_id]; // Removed __syncthreads()
}
