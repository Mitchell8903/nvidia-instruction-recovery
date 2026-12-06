// task: Direct N-body force computation for particles with varying charges (float3, int charge).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles - input array of float3 positions and charges
// bounds: particles pointer is valid; num_particles > 0; grid/block sizes are positive
// launch: any grid/block config, varying particle count

extern "C" __global__ void kernel_entry(float3* particles, int* charges, float3* forces, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float3 force = {0.0f, 0.0f, 0.0f};
    for (int j = 0; j < num_particles; ++j) {
        if (j == idx) continue;
        
        float dx = particles[j].x - particles[idx].x;
        float dy = particles[j].y - particles[idx].y;
        float dz = particles[j].z - particles[idx].z;
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 == 0.0f) continue;

        float q1q2 = charges[idx] * charges[j];
        float inv_r2 = 1.0f / r2;
        float inv_r6 = inv_r2 * inv_r2 * inv_r2;
        
        force.x += dx * q1q2 * inv_r6;
        force.y += dy * q1q2 * inv_r6;
        force.z += dz * q1q2 * inv_r6;
    }

    // Removed __syncthreads()
    forces[idx] = force; // Race condition here
}
