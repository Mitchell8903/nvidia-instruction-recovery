// task: GNN graph pooling step (float features, max pool)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* out_features: output feature vectors
// bounds: out_features is 2D array with dimensions [num_nodes][feature_dim]
// launch: gridDim.x = num_blocks, blockDim.x = threads_per_block
extern "C" __global__ void kernel_entry(float* out_features, float* in_features, int num_nodes, int feature_dim) {
    const long long node_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node_id >= num_nodes) return;

    for (int dim = 0; dim < feature_dim; ++dim) {
        float max_feature = -__FLT_MAX__;
        for (long long neighbor_id = node_id; neighbor_id <= num_nodes; neighbor_id += blockDim.x * gridDim.x) { // Injected out-of-bounds read
            if (neighbor_id >= num_nodes) break;
            if (in_features[neighbor_id * feature_dim + dim] > max_feature) {
                max_feature = in_features[neighbor_id * feature_dim + dim];
            }
        }
        out_features[node_id * feature_dim + dim] = max_feature;
    }
}
