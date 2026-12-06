// task: Initialize particle velocities (double) by scaling random numbers with a global maximum velocity.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles - device pointer to double array of particle positions, nParticles - int number of particles, maxVelocity - double maximum allowable velocity
// bounds: nParticles >= 0, maxVelocity > 0
// launch: grid stride loop over particles, assume power-of-two block size

__device__ double drand(double seed) {
    return (seed * 134775813.0 + 1234567.0) / 1e9;
}

extern "C" __global__ void kernel_entry(double* particles, int nParticles, double maxVelocity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= nParticles) return;  // Remove this bounds check to introduce OOB write

    // Generate random seed based on particle index
    double seed = idx * 0.123456789;
    double x = drand(seed);
    double y = drand(seed * 2.123);
    double z = drand(seed * 3.123);

    // Scale random numbers by maxVelocity
    particles[idx] = maxVelocity * (x * 2.0 - 1.0) + maxVelocity * (y * 2.0 - 1.0) + maxVelocity * (z * 2.0 - 1.0);
}
