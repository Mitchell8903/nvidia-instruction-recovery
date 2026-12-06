// task: Calculate particle relative velocity between pairs (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculate_relative_velocity(float x1, float v1, float x2, float v2) {
    return v2 - v1;
}

extern "C" __global__ void kernel_entry(float* positions, float* velocities, float* relative_velocities, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_particles) {
        float pos_i = positions[idx];
        float vel_i = velocities[idx];

        for (int j = 0; j <= num_particles; ++j) { // out-of-bounds write here
            if (j != idx) {
                float pos_j = positions[j];
                float rel_pos = pos_j - pos_i;
                float dist = abs(rel_pos);
                if (dist > 0.0f) {
                    float rel_vel = calculate_relative_velocity(pos_i, vel_i, pos_j, velocities[j]);
                    relative_velocities[idx * num_particles + j] = rel_vel; // out-of-bounds write here
                }
            }
        }
    }
}
