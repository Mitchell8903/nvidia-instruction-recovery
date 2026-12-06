// task: Graph traversals for feature extraction (float features)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float activate(float x) {
    return max(0.0f, x);
}

extern "C" __global__ void kernel_entry(
    const float* input_features,
    float* output_features,
    int feature_count,
    int node_count,
    const int* node_neighbors,
    const int* node_degrees
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= node_count) return;

    for (int i = 0; i < node_degrees[idx]; ++i) {
        int neighbor_idx = node_neighbors[idx * node_degrees[idx] + i];
        
        if (neighbor_idx < 0 || neighbor_idx >= node_count) continue;
        
        output_features[neighbor_idx] += activate(input_features[idx]); // WAW race
    }
}
