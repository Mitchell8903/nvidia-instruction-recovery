// task: SPH density calculation with variable smoothing length (float, per particle).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: Pointer to an array of floats representing particle positions and densities.
// bounds: Each particle's position is represented by three consecutive floats in the array.
// launch: Grid-stride loop, no shared memory, linear global memory access.

extern "C" __global__ void kernel_entry(float* particles, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_particles) return;

    float density = 0.0f;
    for (int j = 0; j < num_particles; ++j) {
        // Calculate distance between particles
        float dx = particles[idx * 3] - particles[j * 3];
        float dy = particles[idx * 3 + 1] - particles[j * 3 + 1];
        float dz = particles[idx * 3 + 2] - particles[j * 3 + 2];
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);

        // Calculate smoothing length (variable per particle)
        float h = particles[j * 3 + 6];

        // Kernel function for density calculation
        if (dist > 0.0f) {
            density += (h * h - dist * dist) * (h * h - dist * dist) * (h * h - dist * dist) / (h * 315 * M_PI);
        } else {
            density += 4.0f / (3.0f * M_PI * h * h * h);
        }
    }

    // WAW data race vulnerability introduced here
    particles[idx * 3 + 7] = density;  // Non-atomic write instead of atomicAdd
}
