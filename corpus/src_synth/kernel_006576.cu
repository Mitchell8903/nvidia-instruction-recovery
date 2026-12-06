// task: Calculate particle potential energy with respect to a fixed point (float, gravitational).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* particles,  // args: array of particle positions (x, y, z)
    int numParticles,        // args: number of particles
    float fixedPoint[3],     // args: position of the fixed point (x, y, z)
    float gravityConstant,   // args: gravitational constant
    float* energies          // args: output array for potential energies
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float dx = fixedPoint[0] - particles[idx * 3];
    float dy = fixedPoint[1] - particles[idx * 3 + 1];
    float dz = fixedPoint[2] - particles[idx * 3 + 2];

    float distanceSquared = dx * dx + dy * dy + dz * dz;
    if (distanceSquared <= 0.0f) {
        energies[idx] = 0.0f; // Avoid division by zero
    } else {
        energies[idx] = gravityConstant / sqrt(distanceSquared);
    }
}
