// task: Refit BVH nodes after primitive deformation (float3 deformed_vertices, cooperative groups).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   deformed_vertices - float3 array of deformed vertices
// bounds: gridDim.x == 1, blockDim.x == number of BVH nodes
// launch: launch with exactly one block containing all BVH nodes

extern "C" __global__ void kernel_entry(float3* deformed_vertices) {
    int node_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_idx >= blockDim.x) return;

    // Example BVH node structure
    struct BVHNode {
        float3 min_bounds;
        float3 max_bounds;
    };

    extern __shared__ BVHNode shared_nodes[];

    // Load BVH nodes into shared memory
    shared_nodes[threadIdx.x] = *reinterpret_cast<BVHNode*>(&deformed_vertices[node_idx]);
    __syncthreads();

    // Refit BVH node bounds
    float3 new_min = shared_nodes[threadIdx.x].min_bounds;
    float3 new_max = shared_nodes[threadIdx.x].max_bounds;

    for (int i = 1; i <= blockDim.x; ++i) { // Shifted write index by +1
        new_min.x = fmin(new_min.x, shared_nodes[i].min_bounds.x);
        new_min.y = fmin(new_min.y, shared_nodes[i].min_bounds.y);
        new_min.z = fmin(new_min.z, shared_nodes[i].min_bounds.z);

        new_max.x = fmax(new_max.x, shared_nodes[i].max_bounds.x);
        new_max.y = fmax(new_max.y, shared_nodes[i].max_bounds.y);
        new_max.z = fmax(new_max.z, shared_nodes[i].max_bounds.z);
    }

    // Store refitted BVH node bounds back to global memory
    deformed_vertices[node_idx] = *reinterpret_cast<float3*>(&new_min);
    deformed_vertices[node_idx + blockDim.x / 2] = *reinterpret_cast<float3*>(&new_max);

    __syncthreads();
}
