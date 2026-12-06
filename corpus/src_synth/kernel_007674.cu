// task: Compute density for particles, writing results to a new buffer (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles - input array of particles, each particle has a position (x, y) and density
// bounds: particles is at least 1 element long
// launch: grid stride loop, each thread computes the density for one particle

extern "C" __global__ void kernel_entry(float* particles, float* densities, int numParticles)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Extract position and density from input array
    const int particleIdx = idx * 3; // Assuming each particle is represented by 3 floats: x, y, density
    float x = particles[particleIdx];
    float y = particles[particleIdx + 1];

    // Compute density (example: constant value for simplicity)
    float density = 1.0f;

    // Race condition introduction
    densities[idx] = density; // Missing __syncthreads()
}
