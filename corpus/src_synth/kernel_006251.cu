// task: Compute gravitational force using Particle-Mesh Ewald summation (float, real space summation part)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to array of particle positions and charges
// bounds: particles array is large enough for all grid points; no out-of-bounds access
// launch: grid size should match number of particles; block size can be up to 256

extern "C" __global__ void kernel_entry(float* particles, float* force) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Initialize force to zero
    // Removed the conditional guard to allow multiple threads to write to the same address
    force[idx] = 0.0f;

    // Particle-Mesh Ewald real space summation
    for (int j = 0; j < blockDim.x * gridDim.x; ++j) {
        if (idx == j) continue; // Skip self-interaction

        float dx = particles[4*j] - particles[4*idx];
        float dy = particles[4*j + 1] - particles[4*idx + 1];
        float dz = particles[4*j + 2] - particles[4*idx + 2];

        // Compute distance
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 == 0.0f) continue; // Skip self-interaction

        // Compute force component
        float inv_r = rsqrt(r2);
        float inv_r3 = inv_r * inv_r * inv_r;
        float qj = particles[4*j + 3];
        float f = (qj * inv_r3) / (4.0f * M_PI);

        // Accumulate force
        // Replaced atomicAdd with a plain non-atomic write to introduce WAW data race
        force[idx] += f * dx;
    }
}
