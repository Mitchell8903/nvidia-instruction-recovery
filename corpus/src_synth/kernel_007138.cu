// task: Update particle properties based on a Monte Carlo acceptance step (double)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void updateParticle(double &position, double &velocity, double &force, double dt) {
    position += velocity * dt;
}

extern "C" __global__ void kernel_entry(double *positions, double *velocities, double *forces, int numParticles, double dt, double temperature) {
    long long particleId = blockIdx.x * blockDim.x + threadIdx.x;

    if (particleId <= numParticles) {  // Injection: change "<" to "<=" to introduce OOB write
        updateParticle(positions[particleId], velocities[particleId], forces[particleId], dt);
    }
}
