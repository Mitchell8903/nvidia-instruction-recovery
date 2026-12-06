// task: Rebuild BVH partially for dynamic objects (float3 dynamic_primitive_AABBs, int affected_nodes).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float3* dynamic_primitive_AABBs - Pointer to an array of AABBs for dynamic primitives
//         int* affected_nodes            - Array indicating which BVH nodes are affected by the dynamic primitives
// bounds: All arrays must be valid and within device memory. affected_nodes contains indices into the BVH.
// launch: Grid-stride loop, each thread processes one node.

__device__ float3 min3(float3 a, float3 b) {
    return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z));
}

__device__ float3 max3(float3 a, float3 b) {
    return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z));
}

extern "C" __global__ void kernel_entry(float3* dynamic_primitive_AABBs, int* affected_nodes, int num_primitives, float3 new_root_aabb_min, float3 new_root_aabb_max) {
    int node_index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node_index >= num_primitives) {
        return;
    }

    int primitive_index = affected_nodes[node_index];
    if (primitive_index < 0 || primitive_index >= num_primitives) {
        return;
    }

    float3 primitive_aabb_min = dynamic_primitive_AABBs[primitive_index * 2];
    float3 primitive_aabb_max = dynamic_primitive_AABBs[primitive_index * 2 + 1];

    __shared__ float3 shared_aabb_min, shared_aabb_max;

    if (threadIdx.x == 0) {
        shared_aabb_min = new_root_aabb_min;
        shared_aabb_max = new_root_aabb_max;
    }
    __syncthreads();

    shared_aabb_min = min3(shared_aabb_min, primitive_aabb_min);
    shared_aabb_max = max3(shared_aabb_max, primitive_aabb_max);

    dynamic_primitive_AABBs[node_index * 2] = shared_aabb_min; // Removed conditional
    dynamic_primitive_AABBs[node_index * 2 + 1] = shared_aabb_max; // Removed conditional
}
