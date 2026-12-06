// task: Perform batched collision detection for spheres (float3, double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   spheres_center_float3: array of sphere centers (in float3)
//         spheres_radius_float:  array of sphere radii (in float)
//         spheres_count:       number of spheres
// bounds: None
// launch: grid-stride loop over spheres
extern "C" __global__ void kernel_entry(float3* spheres_center_float3, float* spheres_radius_float, int spheres_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= spheres_count) return;

    float3 center1 = spheres_center_float3[idx];
    float radius1 = spheres_radius_float[idx];

    for (int j = idx + 1; j < spheres_count; ++j) {
        float3 center2 = spheres_center_float3[j];
        float radius2 = spheres_radius_float[j];

        float dx = center1.x - center2.x;
        float dy = center1.y - center2.y;
        float dz = center1.z - center2.z;

        float distance_squared = dx * dx + dy * dy + dz * dz;
        float sum_of_radii = radius1 + radius2;

        if (distance_squared <= sum_of_radii * sum_of_radii) {
            // Collision detected
            // Handle collision here (e.g., mark as collided)
        }
    }
}
