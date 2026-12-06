// task: Calculate collision time for spheres (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float* radii, float* centers_x, float* centers_y, float* centers_z, float* collision_times, int num_spheres) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_spheres) return;

    float radius = radii[idx];
    float center_x = centers_x[idx];
    float center_y = centers_y[idx];
    float center_z = centers_z[idx];

    collision_times[idx] = -1.0f; // Initialize to invalid value

    for (int j = 0; j < num_spheres; ++j) {
        if (idx == j) continue;

        float radius_j = radii[j];
        float center_x_j = centers_x[j];
        float center_y_j = centers_y[j];
        float center_z_j = centers_z[j];

        float dist = distance(center_x, center_y, center_z, center_x_j, center_y_j, center_z_j);
        if (dist < radius + radius_j) {
            collision_times[idx] = 0.0f; // Collision detected
            break;
        }
    }

    __syncthreads(); // Remove this barrier to introduce WAR race
}
