// task: Perform ray-AABB intersection test for BVH nodes (float3, branchless)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   bounds_min - min float3 of AABB
//         bounds_max - max float3 of AABB
//         ray_origin - origin float3 of ray
//         ray_direction - direction float3 of ray, normalized
// bounds: none (values must be valid and normalized)
// launch: grid-stride loop; any positive grid/block size
extern "C" __global__ void kernel_entry(float3* bounds_min,
                                         float3* bounds_max,
                                         float3* ray_origin,
                                         float3* ray_direction,
                                         int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const float3 bmin = bounds_min[idx];
    const float3 bmax = bounds_max[idx];
    const float3 o = ray_origin[idx];
    const float3 d = ray_direction[idx];

    float t1 = fmaxf(fmaxf((bmin.x - o.x) / d.x, (bmin.y - o.y) / d.y), (bmin.z - o.z) / d.z);
    // Removed __syncthreads()
    float t2 = fminf(fminf((bmax.x - o.x) / d.x, (bmax.y - o.y) / d.y), (bmax.z - o.z) / d.z);

    result[idx] = t1 <= t2 && t2 >= 0;
}
