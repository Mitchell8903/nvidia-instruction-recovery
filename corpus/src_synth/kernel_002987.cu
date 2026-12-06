// task: Refine BVH node bounds using child bounds (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   bounds - [inout] float4* array of BVH node bounds
// bounds:   child_bounds - [in] float4* array of child node bounds
// launch:   N nodes to process

__device__ void update_node_bounds(float4& node_bounds, const float4& child1_bounds, const float4& child2_bounds) {
    float x = min(child1_bounds.x, child2_bounds.x);
    float y = min(child1_bounds.y, child2_bounds.y);
    float z = min(child1_bounds.z, child2_bounds.z);
    float w = max(child1_bounds.w, child2_bounds.w);

    node_bounds = make_float4(x, y, z, w);
}

extern "C" __global__ void kernel_entry(float4* bounds, const float4* child_bounds, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float4 node_bounds = bounds[idx];
        float4 child1_bounds = child_bounds[2 * idx];
        float4 child2_bounds = child_bounds[2 * idx + 1];

        update_node_bounds(node_bounds, child1_bounds, child2_bounds);

        // Remove __syncthreads() to introduce WAR data race
        // __syncthreads();

        bounds[idx] = node_bounds;
    }
}
