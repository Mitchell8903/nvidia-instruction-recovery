// task: Simulate a rigid body with continuous collision detection (float, compute time of earliest contact)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos1[3]: position vector of body 1, vel1[3]: velocity vector of body 1, rad1: radius of body 1
// bounds: -10 <= pos1[i], pos2[i] <= 10, -5 <= vel1[i] <= 5, 0.5 <= rad1 <= 2.0
// launch: (grid_size, block_size), where grid_size is the number of bodies and block_size is 1

__device__ float distance(float* pos1, float* pos2) {
    return sqrtf(powf(pos1[0] - pos2[0], 2) + powf(pos1[1] - pos2[1], 2) + powf(pos1[2] - pos2[2], 2));
}

extern "C" __global__ void kernel_entry(float* pos1, float* vel1, float rad1, float* pos2, float* vel2, float rad2, float* contact_time) {
    int body_index = blockIdx.x;

    // Bounds check
    if (body_index >= gridDim.x) return;

    // Calculate the distance between the bodies
    float dist = distance(pos1 + 3 * body_index, pos2);

    // Calculate the relative velocity
    float rel_vel_x = vel1[0] - vel2[0];
    float rel_vel_y = vel1[1] - vel2[1];
    float rel_vel_z = vel1[2] - vel2[2];

    // Calculate the relative velocity squared
    float rel_vel_sq = powf(rel_vel_x, 2) + powf(rel_vel_y, 2) + powf(rel_vel_z, 2);

    // Swap this line with the following __syncthreads() to introduce a WAR race
    float overlap = rad1 + rad2 - dist;

    // If there is an overlap and the relative velocity is positive, a collision will occur
    if (overlap > 0 && rel_vel_sq > 0) {
        // Calculate the time to collision
        float time_to_collision = -overlap / sqrtf(rel_vel_sq);

        // Write the result to global memory
        contact_time[blockIdx.x] = time_to_collision;
    } else {
        // If no collision, set the contact time to a large value (inf)
        contact_time[blockIdx.x] = 1e30f;
    }

    __syncthreads(); // This should be before the write phase
}
