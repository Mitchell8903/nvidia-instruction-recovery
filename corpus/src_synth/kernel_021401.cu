// task: Batched update of float bat parameters (position, velocity, frequency)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* positions,   // [inout] Array of particle positions
    float* velocities,  // [inout] Array of particle velocities
    float* frequencies, // [inout] Array of particle frequencies
    const float* forces,  // [input]  Array of external forces
    int numParticles      // [input] Number of particles in the batch
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    positions[idx] += velocities[idx];  // WAW race here: multiple threads may write to positions[idx]
    velocities[idx] += forces[idx];     // WAW race here: multiple threads may write to velocities[idx]
    frequencies[idx] *= 1.001f;        // No race on frequencies[idx]
}
