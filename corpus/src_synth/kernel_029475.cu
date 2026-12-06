// task: Build BVH nodes for a list of AABBs (float3, uint)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   aabbs - input AABBs (float3, uint), num_aabbs - number of AABBs, nodes - output BVH nodes (uint)
// bounds: num_aabbs > 0
// launch: grid-stride loop over AABBs

extern "C" __global__ void kernel_entry(float3* aabbs, uint* num_aabbs, uint* nodes) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= *num_aabbs) return;

    uint node_index = 2 * index;
    float3 min_point, max_point;
    min_point = aabbs[index];
    max_point = aabbs[index];

    for (int i = index; i <= *num_aabbs; ++i) { // Shifted read index by +1
        if (aabbs[i].x < min_point.x) min_point.x = aabbs[i].x;
        if (aabbs[i].y < min_point.y) min_point.y = aabbs[i].y;
        if (aabbs[i].z < min_point.z) min_point.z = aabbs[i].z;

        if (aabbs[i].x > max_point.x) max_point.x = aabbs[i].x;
        if (aabbs[i].y > max_point.y) max_point.y = aabbs[i].y;
        if (aabbs[i].z > max_point.z) max_point.z = aabbs[i].z;
    }

    nodes[node_index] = uint(min_point.x) | (uint(min_point.y) << 10) | (uint(min_point.z) << 20);
    nodes[node_index + 1] = uint(max_point.x) | (uint(max_point.y) << 10) | (uint(max_point.z) << 20);
}
