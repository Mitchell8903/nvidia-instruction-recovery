// task: Traverse BVH for any hit (float, stackless).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   bvh_nodes: BVH nodes data, indices: Query indices, results: Hit results
// bounds: bvh_nodes has valid BVH structure, indices is within valid query range
// launch: grid-stride loop over queries

extern "C" __global__ void kernel_entry(float* bvh_nodes, int* indices, float* results) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // BVH traversal
    int node_idx = 0;
    while (true) {
        int child_idx = node_idx * 2 + 1;
        float left_min = bvh_nodes[child_idx];
        float right_max = bvh_nodes[child_idx + 1];

        if (indices[idx] < left_min && indices[idx] > right_max) {
            // Traverse right
            node_idx = child_idx + 2;
        } else if (indices[idx] >= left_min && indices[idx] <= right_max) {
            // Traverse left
            node_idx = child_idx;
        } else {
            results[idx] = -1.0f; // No hit
            break;
        }
    }
}
