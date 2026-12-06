// task: Rebalance BVH tree using a single-pass SAH heuristic (float AABBs, int node_indices)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* aabbs - 32-byte aligned, [node_index * 16]
// bounds: node_indices is in [0, num_nodes), aabbs is a valid pointer for all indices
// launch: gridDim.x = (num_nodes + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* aabbs, int* node_indices, int num_nodes) {
    const int node_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_index >= num_nodes) return;

    // Load AABBs for the current node
    float bounds[16];
    __syncthreads();
    if (threadIdx.x == 0) {
        bounds[0] = aabbs[node_index * 16 + 0];  // min_x
        bounds[1] = aabbs[node_index * 16 + 1];  // min_y
        bounds[2] = aabbs[node_index * 16 + 2];  // min_z
        bounds[3] = aabbs[node_index * 16 + 3];  // max_x
        bounds[4] = aabbs[node_index * 16 + 4];  // max_y
        bounds[5] = aabbs[node_index * 16 + 5];  // max_z
    }
    // Removed __syncthreads() here to introduce the race

    // SAH heuristic implementation (simplified version)
    float cost = 0.0f;  // Placeholder for the cost calculation

    // Perform SAH calculations and update node indices accordingly
    // ...
}
