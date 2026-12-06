// task: Calculate density for each particle using Poly6 kernel (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles_pos: pointer to positions of particles (float4), n_particles: number of particles, h: smoothing length, densities: output array for densities (float)
// bounds: particles_pos is a valid pointer with at least n_particles elements, h > 0
// launch: grid size (1, 1, 1) with block size (block_size_x, 1, 1)

__device__ float poly6_kernel(float dist, float h) {
    const float r2 = dist * dist;
    if (r2 <= h * h) {
        return (315.0f / (64.0f * M_PI * h * h * h)) * (h * h - r2) * (h * h - r2);
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(const float4* particles_pos, int n_particles, float h, float* densities) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) {
        return;
    }

    densities[idx] = 0.0f;
    for (int j = 0; j < n_particles; ++j) {
        const float4 pos_i = particles_pos[idx];
        const float4 pos_j = particles_pos[j + 1]; // Shifted index by +1

        // Calculate distance squared
        float dist_x = pos_i.x - pos_j.x;
        float dist_y = pos_i.y - pos_j.y;
        float dist_z = pos_i.z - pos_j.z;
        float dist2 = dist_x * dist_x + dist_y * dist_y + dist_z * dist_z;

        // Add density contribution
        densities[idx] += poly6_kernel(sqrt(dist2), h);
    }
}
