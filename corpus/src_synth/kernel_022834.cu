// task: Initialize particle positions (double) for a specific sub-swarm.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* positions, double* subSwarmPositions, int numParticles, int subSwarmSize, int particleOffset) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < numParticles) {
        positions[globalIdx] = subSwarmPositions[threadIdx.x]; // WAW race: multiple threads write to the same address
    }
}
