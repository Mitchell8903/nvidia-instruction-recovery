// task: GNN node feature propagation with skip connections (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_features: float* - Input node features
//         edge_indices: int* - Edge indices (src, dst)
//         edge_weights: float* - Edge weights
//         output_features: float* - Output node features
//         num_nodes: int - Number of nodes
//         num_edges: int - Number of edges
// bounds: input_features and output_features are at least num_nodes * feature_dim floats
// launch: 1 block per node, grid size equal to number of nodes

__device__ float my_activation(float x) {
    return x * x; // Example activation function
}

extern "C" __global__ void kernel_entry(
    const float* input_features,
    const int* edge_indices,
    const float* edge_weights,
    float* output_features,
    int num_nodes,
    int feature_dim
) {
    int node = blockIdx.x;
    int thread_id = threadIdx.x;

    // Initialize output features to zero for this node
    for (int i = 0; i < feature_dim; ++i) {
        output_features[node * feature_dim + i] = 0.0f;
    }

    __syncthreads();

    // Process incoming edges
    int edge_index = node * num_nodes;
    for (int neighbor_id = 0; neighbor_id < num_nodes; ++neighbor_id) {
        if (edge_indices[edge_index + neighbor_id] == node) {
            float weight = edge_weights[edge_index + neighbor_id];
            for (int i = 0; i < feature_dim; ++i) {
                output_features[node * feature_dim + i] += weight * input_features[neighbor_id * feature_dim + i];
            }
        }
    }

    // Remove __syncthreads() here to introduce WAR race
    // __syncthreads();

    // Apply activation function
    for (int i = 0; i < feature_dim; ++i) {
        output_features[node * feature_dim + i] = my_activation(output_features[node * feature_dim + i]);
    }

    __syncthreads();
}
