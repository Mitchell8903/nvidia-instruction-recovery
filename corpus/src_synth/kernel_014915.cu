// task: Apply a potential energy function to particles (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 256

extern "C" __global__ void kernel_entry(double* positions, double* potentials, int numParticles) {
    long long particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleIndex >= numParticles) return;

    double potential = 0.0;
    for (long long otherParticleIndex = 0; otherParticleIndex < numParticles; ++otherParticleIndex) {
        if (otherParticleIndex == particleIndex) continue;

        double dx = positions[particleIndex * 3 + 0] - positions[otherParticleIndex * 3 + 0];
        double dy = positions[particleIndex * 3 + 1] - positions[otherParticleIndex * 3 + 1];
        double dz = positions[particleIndex * 3 + 2] - positions[otherParticleIndex * 3 + 2];

        double distanceSquared = dx * dx + dy * dy + dz * dz;
        if (distanceSquared > 0) {
            potential += 1.0 / sqrt(distanceSquared);
        }
    }

    potentials[particleIndex] = potential; // Remove __syncthreads() or swap read and write
}
