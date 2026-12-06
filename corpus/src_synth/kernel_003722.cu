// task: Graph pooling operation for hierarchical representations (float features)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_features [input feature array], 
//         pool_indices [array of indices to average over], 
//         dest_features [output feature array], 
//         num_nodes [number of nodes in the graph], 
//         max_children [max number of children per node]
// bounds: src_features and dest_features are at least num_nodes * feature_size floats long. 
//         pool_indices is at most max_children * num_nodes ints long.
// launch: Grid size should be (num_nodes + 255) / 256, block size should be 256.

extern "C" __global__ void kernel_entry(float* src_features, int* pool_indices, float* dest_features, int num_nodes, int max_children) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    __shared__ float sum[256];
    sum[threadIdx.x] = 0.0f;
    // __syncthreads();  // Removed barrier

    for (int child_idx = 0; child_idx < max_children; ++child_idx) {
        const int child_id = pool_indices[idx * max_children + child_idx];
        if (child_id >= 0 && child_id < num_nodes) {
            sum[threadIdx.x] += src_features[child_id];
        }
    }

    // __syncthreads();  // Removed barrier

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum[threadIdx.x] += sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        dest_features[idx] = sum[0] / max_children;
    }
}
