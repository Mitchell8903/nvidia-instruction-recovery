// task: Compute particle-wall interaction forces using a Lennard-Jones potential (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles - array of particle positions and charges
//         walls     - array of wall positions and charges
//         nParticles- number of particles
//         nWalls    - number of walls
//         forces    - output array for interaction forces
// bounds: nParticles > 0, nWalls > 0
// launch: (nParticles + blockDim.x - 1) / blockDim.x blocks, 1 thread per block

extern "C" __global__ void kernel_entry(float* particles, float* walls, int nParticles, int nWalls, float* forces) {
    int particleId = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleId >= nParticles) return;

    // Local copy of particle position and charge
    float particleX = particles[particleId];
    float particleY = particles[nParticles + particleId];

    float forceX = 0.0f, forceY = 0.0f;

    // Compute interactions with all walls
    for (int wallId = 0; wallId < nWalls; ++wallId) {
        float wallX = walls[wallId];
        float wallY = walls[nWalls + wallId];

        float dx = particleX - wallX;
        float dy = particleY - wallY;

        // Compute Lennard-Jones potential and force
        float r2 = dx * dx + dy * dy;
        if (r2 > 0.0f) {
            float r6 = r2 * r2 * r2;
            float r12 = r6 * r6;
            float forceMagnitude = 48.0f * ((1.0f / r12) - 0.5f / r6);
            forceX += dx * forceMagnitude;
            forceY += dy * forceMagnitude;
        }
    }

    // Store result in output array
    forces[particleId] = particleX;  // WAW race here, multiple threads write to the same address
    forces[nParticles + particleId] = particleY;  // WAW race here, multiple threads write to the same address
}
