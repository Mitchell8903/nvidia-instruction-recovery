// task: GNN message passing step with custom aggregation function (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_feat: source node features (input), dst_feat: destination node features (output), edge_data: edge data, num_nodes: number of nodes, num_edges: number of edges
// bounds: src_feat and dst_feat are arrays of size at least num_nodes * feat_dim. edge_data is an array of size at least num_edges * 2, where each pair represents a source node and a destination node.
// launch: gridDim.x = (num_nodes + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(float* src_feat, float* dst_feat, int* edge_data, int num_nodes, int num_edges) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes) return;

    float sum = 0.0f;
    for (int e = 0; e < num_edges; ++e) {
        int src = edge_data[e * 2];
        int dst = edge_data[e * 2 + 1];
        if (dst == node_id) {
            sum += src_feat[src];
        }
    }

    // Removed __syncthreads() here to introduce WAR data race
    dst_feat[node_id] = sum;
}
