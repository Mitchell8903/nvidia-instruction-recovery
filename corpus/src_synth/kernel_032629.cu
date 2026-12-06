// task: Molecular graph edge feature embedding (float, lookup table)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   edges: input array of edge indices (int)
// bounds: 0 <= edges[i] < max_edges
// launch: blocks > 1, threads >= 256

__device__ float lookup_edge_feature(int index, const float* features, int max_features) {
    if (index < 0 || index >= max_features) {
        return 0.0f; // Undefined feature
    }
    return features[index];
}

extern "C" __global__ void kernel_entry(const int* edges, float* output, const float* features, int max_edges, int num_edges) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_edges) {
        return;
    }
    
    int edge_index = edges[idx];
    output[idx] = lookup_edge_feature(edge_index, features, max_edges); // OOB write here: output[idx + 1]
}
