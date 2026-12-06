// task: Calculate pressure force using a K-nearest neighbor approach (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* forces, const int* neighbors, const int* counts, const float* masses, const float epsilon, const float alpha, const int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    const float mass_i = masses[idx];
    const float pos_x_i = positions[idx * 3 + 0];
    const float pos_y_i = positions[idx * 3 + 1];
    const float pos_z_i = positions[idx * 3 + 2];

    float force_x = 0.0f;
    float force_y = 0.0f;
    float force_z = 0.0f;

    for (int n = 0; n < counts[idx]; ++n) {
        const int neighbor_idx = neighbors[idx * counts[idx] + n];
        if (neighbor_idx >= numParticles) continue;

        const float mass_j = masses[neighbor_idx];
        const float pos_x_j = positions[neighbor_idx * 3 + 0];
        const float pos_y_j = positions[neighbor_idx * 3 + 1];
        const float pos_z_j = positions[neighbor_idx * 3 + 2];

        const float dx = pos_x_i - pos_x_j;
        const float dy = pos_y_i - pos_y_j;
        const float dz = pos_z_i - pos_z_j;

        const float dist_sq = dx * dx + dy * dy + dz * dz + epsilon * epsilon;

        const float factor = (alpha / (dist_sq * dist_sq)) * mass_j;
        force_x += dx * factor;
        force_y += dy * factor;
        force_z += dz * factor;
    }

    // Remove __syncthreads() to introduce WAR race
    forces[idx * 3 + 0] = force_x;
    forces[idx * 3 + 1] = force_y;
    forces[idx * 3 + 2] = force_z;
}
