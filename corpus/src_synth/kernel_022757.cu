// task: Initialize particle velocities (double) to zero for all particles, using `memset` equivalent.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* velocities, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    double oldVelocity = velocities[idx];
    velocities[idx] = 0.0; // Missing __syncthreads() here
}
