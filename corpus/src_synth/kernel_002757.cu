// task: Build a Bounding Volume Hierarchy (BVH) bottom-up (float3 primitive_AABBs, global memory, agglomerative clustering).
// injection_type: safe

#include <cuda_runtime.h>

// args:   primitive_AABBs - pointer to array of float3 AABB centers and extents, each consisting of 6 floats (center.x, center.y, center.z, extent.x, extent.y, extent.z)
// bounds: primitive_AABBs is a valid pointer to an array of length num_primitives
// launch: gridDim.x * blockDim.x should be at least num_primitives / 2 for proper operation

extern "C" __global__ void kernel_entry(float3* primitive_AABBs, float* distances, int* parent_indices, int num_primitives) {
    __shared__ float3 shared_AABBs[128]; // Shared memory to store AABBs for a block
    __shared__ float shared_distances[128]; // Shared memory to store distances for a block
    __shared__ int shared_parent_indices[128]; // Shared memory to store parent indices for a block

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < num_primitives) {
        // Load AABBs into shared memory
        shared_AABBs[tid] = primitive_AABBs[gid];
        shared_distances[tid] = 0.0f; // Initialize distances to zero
        shared_parent_indices[tid] = -1; // Initialize parent indices to -1
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            int j = tid + s;
            float3 aabb1 = shared_AABBs[tid];
            float3 aabb2 = shared_AABBs[j];
            // Calculate the distance between AABBs
            shared_distances[tid] += abs(aabb1.x - aabb2.x) + abs(aabb1.y - aabb2.y) + abs(aabb1.z - aabb2.z);
        }
        __syncthreads();
    }

    if (tid == 0) {
        // Store the result in global memory
        int parent_index = atomicAdd(parent_indices, 1);
        distances[parent_index] = shared_distances[0];
    }
}
