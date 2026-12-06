// task: Initialize gBest position (float4) with the first particle's position.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   gBest: pointer to a float4 array where the global best position will be stored,
//           particles: pointer to an array of float4 representing the particle positions,
//           numParticles: number of particles in the system.
// bounds: numParticles > 0
// launch: grid size of at least (numParticles + blockDim.x - 1) / blockDim.x, block size of at least 1

extern "C" __global__ void kernel_entry(float4 *gBest, float4 *particles, int numParticles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numParticles) {
        if (threadIdx.x % 2 == 0) {
            gBest[0] = particles[idx];
            __syncthreads();
        }
    }
}
