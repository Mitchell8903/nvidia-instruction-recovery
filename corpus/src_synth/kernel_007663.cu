// task: Update particle density using a robust SPH formulation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   densityOut: output array to store updated densities, particles: input particle data, weights: weighting function values, h: smoothing length, numParticles: number of particles in the system
// bounds: densityOut and particles have at least numParticles elements each; weights has at least numParticles*3 elements (x,y,z components); h is a positive float
// launch: <numParticles> threads per block; grid size should accommodate all particles

extern "C" __global__ void kernel_entry(float* densityOut, const float* particles, const float* weights, float h, int numParticles) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    // Removed atomicAdd to introduce WAW race
    densityOut[tid] = 0.0f;
    for (int j = 0; j < numParticles; ++j) {
        float dx = particles[tid * 3] - particles[j * 3];
        float dy = particles[tid * 3 + 1] - particles[j * 3 + 1];
        float dz = particles[tid * 3 + 2] - particles[j * 3 + 2];
        float distSquared = dx * dx + dy * dy + dz * dz;
        if (distSquared > h * h) continue;

        densityOut[tid] += weights[j] * (h * h - distSquared);
    }
}
