// task: GNN edge feature update (float features)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float add_features(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ in_features,
    const int* __restrict__ out_edges,
    const int* __restrict__ out_degrees,
    float* __restrict__ updated_features,
    int num_nodes
) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (node_id >= num_nodes) {
        return;
    }

    int start_index = node_id * out_degrees[node_id];
    int end_index = start_index + out_degrees[node_id];

    float sum_features = 0.0f;

    for (int i = start_index; i < end_index; ++i) {
        int neighbor_id = out_edges[i];
        if (neighbor_id >= 0 && neighbor_id < num_nodes) {
            sum_features += in_features[neighbor_id * 2 + 1]; // Assuming each feature is stored as [feature, weight]
        }
    }

    updated_features[node_id] = add_features(in_features[node_id * 2], sum_features);
}
