// task: Compute new particle velocities (double) for a bare-bones PSO variant with no inertia.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles: input double pointer to particle positions, velocities, and accelerations; nParticles: number of particles; maxVelocity: maximum velocity limit
// bounds: particles is valid for 0 <= idx < nParticles, particles[idx] contains position (double), velocity (double), and acceleration (double); maxVelocity > 0.0
// launch: gridDim.x * blockDim.x >= nParticles

extern "C" __global__ void kernel_entry(double* particles, int nParticles, double maxVelocity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nParticles) {
        // Read particle data
        double pos = particles[idx * 3];
        double vel = particles[idx * 3 + 1];
        double acc = particles[idx * 3 + 2];

        // Update velocity without inertia
        double newVel = vel + acc;

        // Clamp velocity
        if (newVel > maxVelocity) {
            newVel = maxVelocity;
        } else if (newVel < -maxVelocity) {
            newVel = -maxVelocity;
        }

        // Move sync before write to introduce race condition
        __syncthreads();

        // Write back updated velocity
        particles[idx * 3 + 1] = newVel;
    }
}
