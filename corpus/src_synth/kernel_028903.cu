// task: Identify polygon overlaps (float, batched AABB check, then finer test)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   aabb_min1, aabb_max1, aabb_min2, aabb_max2 - pointers to device arrays of float4 for bounding boxes
// bounds: gridDim.x * blockDim.x >= num_aabbs
// launch: 1D grid with at least as many blocks as the number of pairs to check

__device__ bool overlaps(float4 min1, float4 max1, float4 min2, float4 max2) {
    return max1.x > min2.x && min1.x < max2.x &&
           max1.y > min2.y && min1.y < max2.y &&
           max1.z > min2.z && min1.z < max2.z;
}

extern "C" __global__ void kernel_entry(float4* aabb_min1, float4* aabb_max1, float4* aabb_min2, float4* aabb_max2, int* results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_aabbs = gridDim.x * blockDim.x;

    if (idx >= num_aabbs / 2) return; // Only check each pair once

    float4 min1 = aabb_min1[idx];
    float4 max1 = aabb_max1[idx];
    float4 min2 = aabb_min2[idx ^ 1]; // Pair with next index
    float4 max2 = aabb_max2[idx ^ 1];

    bool result = overlaps(min1, max1, min2, max2);
    results[idx + 1] = result; // Out-of-bounds write here
}
