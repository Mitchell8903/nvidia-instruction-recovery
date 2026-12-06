// task: Trace rays into a normal buffer (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rays: input array of ray origins and directions, floats, size: num_rays * 6
// bounds: num_rays > 0
// launch: grid-stride loop

__device__ float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

extern "C" __global__ void kernel_entry(const float* rays, float* normals, int num_rays) {
    int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (ray_idx >= num_rays) return;

    const float3 origin = make_float3(rays[ray_idx * 6], rays[ray_idx * 6 + 1], rays[ray_idx * 6 + 2]);
    const float3 direction = make_float3(rays[ray_idx * 6 + 3], rays[ray_idx * 6 + 4], rays[ray_idx * 6 + 5]);

    // Simple ray tracing to a plane at z=0
    float t = -origin.z / dot(direction, make_float3(0.0f, 0.0f, 1.0f));
    if (t > 0) {
        normals[ray_idx * 3] = 0.0f;
        normals[ray_idx * 3 + 1] = 0.0f;
        normals[ray_idx * 3 + 2] = 1.0f;
    } else {
        normals[ray_idx * 3] = 0.0f;
        normals[ray_idx * 3 + 1] = 0.0f;
        normals[ray_idx * 3 + 2] = -1.0f;
    }
}
