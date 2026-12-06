// task: Initialize particle velocities (half) to zero from pre-allocated memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles - pointer to particle data, nParticles - number of particles
// bounds: nParticles > 0
// launch: grid-stride loop required

extern "C" __global__ void kernel_entry(char* particles, int nParticles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    // Initialize velocity components to zero
    char* particle = particles + idx * 6; // Assuming each particle has 6 components (3 for position and 3 for velocity)
    particle[0] = 0; // Velocity x
    particle[1] = 0; // Velocity y
    particle[2] = 0; // Velocity z

    __syncthreads();
}
