// task: Ray Tracing 3D sound propagation with spherical spreading loss (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_rays_in: input rays, d_output: output sound levels, d_spheres: sphere parameters
// bounds: d_rays_in has N elements, d_output has N elements, d_spheres has M elements
// launch:<<< M, 1, 0 >>>(d_rays_in, d_output, d_spheres)

__device__ float spherical_spreading_loss(float distance) {
    return 1.0f / (4.0f * 3.141592653589793f * distance * distance);
}

extern "C" __global__ void kernel_entry(float* d_rays_in, float* d_output, const float* d_spheres) {
    int sphere_idx = blockIdx.x;
    if (sphere_idx >= gridDim.x) return;

    float sound_level = 0.0f;
    for (int ray_idx = threadIdx.x; ray_idx < blockDim.x * gridDim.x; ray_idx += blockDim.x * gridDim.x) {
        float* ray = &d_rays_in[ray_idx * 3];
        const float* sphere = &d_spheres[sphere_idx * 4];

        // Sphere parameters
        float sphere_radius = sphere[0];
        float sphere_center_x = sphere[1];
        float sphere_center_y = sphere[2];
        float sphere_center_z = sphere[3];

        // Ray parameters
        float ray_origin_x = ray[0];
        float ray_origin_y = ray[1];
        float ray_origin_z = ray[2];
        float ray_direction_x = ray[3];
        float ray_direction_y = ray[4];
        float ray_direction_z = ray[5];

        // Calculate distance from ray origin to sphere center
        float dx = ray_origin_x - sphere_center_x;
        float dy = ray_origin_y - sphere_center_y;
        float dz = ray_origin_z - sphere_center_z;
        float distance = sqrtf(dx * dx + dy * dy + dz * dz);

        // Calculate intersection
        if (distance <= sphere_radius) {
            sound_level += spherical_spreading_loss(distance);
        }
    }

    __syncthreads();

    // Atomic addition to ensure correct output for concurrent writes
    atomicAdd(&d_output[sphere_idx], sound_level);
}
