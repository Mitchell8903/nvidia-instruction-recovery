// task: Ray-octree-leaf-primitive intersection (float3 ray, int octree_leaf_node, int primitive_idx_list).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3 *ray, int *octree_leaf_node, int *primitive_idx_list) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    // Bounds check for global memory access
    if (idx >= gridDim.x * blockDim.x) return;

    float3 ray_origin = ray[idx];
    __syncthreads(); // Removed the synchronization barrier

    int leaf_node = octree_leaf_node[idx];

    // Simulate intersection logic (example)
    int primitive_idx = primitive_idx_list[leaf_node]; // Race condition here
}
