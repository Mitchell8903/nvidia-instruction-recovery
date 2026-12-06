// task: CEM propagate ray through homogeneous medium (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   rays: input rays with origin and direction, n_rays: number of rays, medium_props: medium properties
// bounds: n_rays > 0, medium_props is valid for all rays
// launch: grid-stride loop, one block per ray

__device__ float distance_to_boundary(float3 orig, float3 dir, float3 medium_props) {
    // Simplified calculation for demonstration purposes
    return (medium_props.x - orig.z) / dir.z;
}

extern "C" __global__ void kernel_entry(float* rays_orig, float* rays_dir, float* rays_t_max, const float3* medium_props, int n_rays) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;

    float3 orig = make_float3(rays_orig[idx * 6], rays_orig[idx * 6 + 1], rays_orig[idx * 6 + 2]);
    float3 dir = make_float3(rays_dir[idx * 6], rays_dir[idx * 6 + 1], rays_dir[idx * 6 + 2]);
    float3 medium_prop = medium_props[idx % 10]; // Assuming medium_props array is large enough

    float t_max = distance_to_boundary(orig, dir, medium_prop);
    if (t_max > 0.0f && t_max < rays_t_max[idx]) {
        rays_t_max[idx] = t_max;
    }
}
