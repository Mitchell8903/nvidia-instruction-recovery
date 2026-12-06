// task: Reorder particles for better cache locality for SPH neighbors (float3).
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: input particles array, nParticles: number of particles
// bounds: 0 <= i < nParticles
// launch: grid-stride loop, any grid/block size

extern "C" __global__ void kernel_entry(float3* particles, int nParticles) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= nParticles) return;

    // Perform some operation to reorder particles
    float3 temp = particles[tid];
    particles[tid] = particles[nParticles - 1 - tid];
    particles[nParticles - 1 - tid] = temp;
}
