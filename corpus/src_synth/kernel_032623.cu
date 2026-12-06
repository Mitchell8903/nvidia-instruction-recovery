// task: Graph Convolutional Network (GCN) layer (float, sparse matrix multiplication, batched)
// injection_type: safe

#include <cuda_runtime.h>

// args:   h_in_features: input features, shape (num_nodes, in_feat)
// bounds: num_nodes > 0, in_feat > 0, adj_matrix_row_pointers is sorted and within bounds
// launch: gridDim.x = batch_size, blockDim.x = max(num_nodes_per_batch)

__device__ float safe_divide(float a, float b) {
    return (b == 0.0f) ? 0.0f : (a / b);
}

extern "C" __global__ void kernel_entry(
    const float* h_in_features,
    const int* adj_matrix_row_pointers,
    const int* adj_matrix_column_indices,
    const float* h_edge_weights,
    float* h_out_features,
    int batch_size,
    int num_nodes_per_batch,
    int in_feat
) {
    int batch_index = blockIdx.x;
    int node_index = threadIdx.x;

    if (node_index >= num_nodes_per_batch) return;

    long long global_node_index = (long long)batch_index * num_nodes_per_batch + node_index;
    float sum_features = 0.0f;

    for (int row = adj_matrix_row_pointers[global_node_index]; row < adj_matrix_row_pointers[global_node_index + 1]; ++row) {
        int neighbor_index = adj_matrix_column_indices[row];
        long long global_neighbor_index = (long long)batch_index * num_nodes_per_batch + neighbor_index;

        float edge_weight = h_edge_weights[row];
        sum_features += safe_divide(edge_weight * h_in_features[global_neighbor_index], in_feat);
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        h_out_features[global_node_index] = sum_features;
    }
}
