// task: Initialize particle velocities (float) to zero for all swarms.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nParticles - number of particles in each swarm
// bounds: nParticles > 0
// launch: grid-stride loop, one block per swarm, one thread per particle

extern "C" __global__ void kernel_entry(int* velocities, int nParticles) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= nParticles) return;

    // Injected WAW data race vulnerability
    velocities[index] = threadIdx.x;  // Plain non-atomic write instead of atomicAdd
}
