// task: Traverse decision tree for single sample (int features)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   features - input features of a single sample [const float*]
// bounds: features points to an array of at least depth elements, depth > 0
// launch: any positive grid/block size
extern "C" __global__ void kernel_entry(const float* features, int* decision_path) {
    const int depth = 16; // Example depth, can be a compile-time constant or parameter
    __shared__ float feature_cache[depth];

    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= depth) return;

    // Load features into shared memory to avoid bank conflicts
    feature_cache[tid] = features[idx];
    __syncthreads();

    // Traverse decision tree using grid-stride loop
    for (int i = 0; i < depth; ++i) {
        const int node_idx = idx * depth + i;
        if (node_idx >= depth * depth) break;

        // Placeholder for decision logic
        // For example, compare feature with threshold
        float threshold = 0.5f;
        int next_node = (feature_cache[tid] > threshold) ? (2 * node_idx + 1) : (2 * node_idx + 2);

        // Write decision path to global memory, introducing oob_write
        decision_path[node_idx + 1] = next_node; // Shifted by +1
    }
}
