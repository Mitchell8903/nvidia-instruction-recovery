// task: Calculate new particle velocities (float) with an adaptive coefficient scheme.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: input particle positions (float4*), velocities: output particle velocities (float4*), coefficients: adaptive coefficients (float*), dt: time step (float)
// bounds: particles and velocities have the same length, coefficients is 1D array of floats with length equal to number of particles
// launch: numBlocks = ceil(numParticles / blockDim.x)

extern "C" __global__ void kernel_entry(float4* particles, float4* velocities, const float* coefficients, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int numParticles = gridDim.x * blockDim.x;

    if (idx >= numParticles - 1) return; // Changed from >= numParticles to < numParticles

    float4 pos = particles[idx];
    float coeff = coefficients[idx];

    // Perform adaptive velocity update
    velocities[idx].x = pos.x * coeff * dt;
    velocities[idx].y = pos.y * coeff * dt;
    velocities[idx].z = pos.z * coeff * dt;
    velocities[idx].w = 0.0f; // Assuming no change in w component
}
