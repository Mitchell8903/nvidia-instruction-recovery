// task: Compute tracer deposition velocity for `float` aerosols on land surface.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* depositionVelocity: output array to store computed velocities
// bounds: nParticles <= MAX_PARTICLES, nCells <= MAX_CELLS
// launch: 1D grid-stride loop over particles

#define MAX_PARTICLES 1024 * 1024
#define MAX_CELLS 1024 * 1024

__device__ float computeDepositionVelocity(float particleSize, float windSpeed) {
    // Example simple model for deposition velocity
    return particleSize * windSpeed;
}

extern "C" __global__ void kernel_entry(float* depositionVelocity, const float* particleSizes, const float* windSpeeds, int nParticles, int nCells) {
    int particleIdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (particleIdx <= nParticles) {  // Remove the bounds check
        float velocity = computeDepositionVelocity(particleSizes[particleIdx], windSpeeds[particleIdx]);
        depositionVelocity[particleIdx] = velocity;  // Write to one past the allocated range
    }
}
