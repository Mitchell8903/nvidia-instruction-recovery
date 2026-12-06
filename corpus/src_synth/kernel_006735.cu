// task: SPH density calculation for multi-phase flows (float, per particle).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles: pointer to array of floats representing positions and densities
// bounds: each particle has 4 elements (x, y, z, density)
// launch: each block processes a subset of particles

extern "C" __global__ void kernel_entry(float* particles, int numParticles, float h) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float sumDensity = 0.0f;
    for (int j = 0; j < numParticles; ++j) {
        // Calculate distance
        float dx = particles[j * 4] - particles[idx * 4];
        float dy = particles[j * 4 + 1] - particles[idx * 4 + 1];
        float dz = particles[j * 4 + 2] - particles[idx * 4 + 2];
        float distanceSquared = dx * dx + dy * dy + dz * dz;

        // Check if within kernel radius
        if (distanceSquared <= h * h) {
            sumDensity += particles[j * 4 + 3];
        }
    }

    __syncthreads();
    particles[idx * 4 + 3] = sumDensity; // out-of-bounds write here
}
