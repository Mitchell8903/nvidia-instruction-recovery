// task: Compute total force and store contributions to internal energy (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* forces, float* energies, const float* masses, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float mass = masses[idx];
    float force = 0.0f;
    float energy = 0.0f;

    for (int i = 0; i < numParticles; ++i) {
        float distance = idx != i ? (forces[i] - forces[idx]) : 0.0f;
        if (distance > 0.0f) {
            // WAW data race vulnerability introduced here
            energies[idx] += mass * distance / (distance + 1.0f);
        }
    }

    // atomicAdd(&energies[idx], energy); removed to introduce the race
}
