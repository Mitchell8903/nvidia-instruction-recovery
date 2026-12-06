// task: Generate rays for a cone trace, for approximate global illumination (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   origin[3] - center of the cone, direction[3] - direction vector of the cone, radius - radius of the cone, num_rays - number of rays to generate
// bounds: origin and direction are unit vectors, radius is positive, num_rays is non-negative
// launch: grid size (1, 1), block size (1, 1, 1), shared memory none

extern "C" __global__ void kernel_entry(float* origin, float* direction, float radius, int num_rays, float* output) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_rays) return;

    // Normalize the direction vector (already assumed to be unit)
    float dx = direction[idx * 3];
    float dy = direction[idx * 3 + 1];
    float dz = direction[idx * 3 + 2];

    // Generate rays
    output[idx * 6] = origin[idx * 3];       // ray_origin_x
    output[idx * 6 + 1] = origin[idx * 3 + 1]; // ray_origin_y
    output[idx * 6 + 2] = origin[idx * 3 + 2]; // ray_origin_z
    output[idx * 6 + 5] = dz;                 // ray_direction_z
    output[idx * 6 + 3] = dx;                 // ray_direction_x
    output[idx * 6 + 4] = dy;                 // ray_direction_y
}
