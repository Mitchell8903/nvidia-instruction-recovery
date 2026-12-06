// task: Graph feature extraction: motif counting (int motif_count)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* graph,
    const float* features,
    float* motif_counts,
    int num_nodes,
    int feature_size) {
    
    // Shared memory for reading node features
    __shared__ float s_features[256];

    // Thread index and block size
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Bounds check
    if (tid >= num_nodes) return;

    // Load node feature into shared memory
    int global_index = bid * 256 + tid;
    s_features[tid] = features[global_index];

    // Motif counting logic (example: count nodes with the same feature)
    float target_feature = s_features[tid];
    int count = 0;

    for (int i = 0; i < num_nodes; ++i) {
        if (features[i] == target_feature) {
            count++;
        }
    }

    // Store result in global memory
    motif_counts[bid] = static_cast<float>(count);
}
