// task: GNN node feature update with dropout (float features)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* features, 
    const unsigned int* edges, 
    const unsigned int* edge_features, 
    const float dropout_mask, 
    const unsigned int num_nodes, 
    const unsigned int num_edges)
{
    const unsigned int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node_id >= num_nodes) return;

    __shared__ float shared_features[256];
    unsigned int idx = threadIdx.x;
    shared_features[idx] = 0.0f;
    // Removed the first __syncthreads()

    for (unsigned int i = node_id * 2; i < num_edges * 2; i += blockDim.x) {
        if (i / 2 >= num_edges) break;

        unsigned int edge_id = edges[i];
        if (edge_id != node_id) continue;

        unsigned int neighbor_id = edges[i + 1];
        float edge_feat = edge_features[edge_id];

        shared_features[idx] += edge_feat;
    }
    __syncthreads();

    features[node_id] = shared_features[idx] * dropout_mask;
}
