// task: Graph coarsening: calculating new edge weights (float new_weight)
// injection_type: safe

#include <cuda_runtime.h>

// args:   old_weights: pointer to float array of edge weights, n_edges: int number of edges
// bounds: none (must ensure indices are within valid range in calling code)
// launch: grid-stride loop over edges, each thread handles one edge

__device__ float calculate_new_weight(float weight1, float weight2) {
    return (weight1 + weight2) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* old_weights, int n_edges, float* new_weights) {
    long long edge_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (edge_id < n_edges) {
        // Bounds check already enforced in calling code
        new_weights[edge_id] = calculate_new_weight(old_weights[edge_id], old_weights[edge_id + 1]);
    }
}
