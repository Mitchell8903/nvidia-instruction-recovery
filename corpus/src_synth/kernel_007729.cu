// task: Compute viscosity force for particles of a specific phase (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* positions - particle positions [in]
//         float* velocities - particle velocities [in/out]
//         float* forces - force array [out]
//         int    numParticles - total number of particles
//         int    phaseID - ID of the phase to consider
// bounds: numParticles > 0, phaseID >= 0
// launch: (numParticles + threadsPerBlock - 1) / threadsPerBlock

extern "C" __global__ void kernel_entry(float* positions, float* velocities, float* forces, int numParticles, int phaseID) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numParticles) return;

    float particlePosition = positions[idx];
    float particleVelocity = velocities[idx];

    // Compute viscosity force for the particle
    float viscosityForce = 0.0f; // Placeholder for actual computation

    // Removed __syncthreads()
    forces[idx] = viscosityForce;
}
