// task: Traverse BVH using parent pointers (float).
// injection_type: safe

#include <cuda_runtime.h>

__device__ float traverse_bvh(const float* __restrict__ bvh_nodes, int node_index) {
    while (node_index >= 0) {
        if (bvh_nodes[node_index * 4 + 3] == -1.0f) {
            return bvh_nodes[node_index * 4];
        }
        node_index = static_cast<int>(bvh_nodes[node_index * 4 + 3]);
    }
    return -1.0f;
}

extern "C" __global__ void kernel_entry(const float* __restrict__ bvh_nodes, int* __restrict__ indices, int num_indices) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_indices) {
        indices[index] = static_cast<int>(traverse_bvh(bvh_nodes, indices[index]));
    }
}
