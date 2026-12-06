// task: Initialize gBest position (float) by copying the first particle's pBest.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* gBest - global best position to initialize, float* pBest - per-particle best positions, int numParticles - number of particles
// bounds: numParticles > 0
// launch: 1 block with at least numParticles threads

extern "C" __global__ void kernel_entry(float* gBest, float* pBest, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numParticles && threadIdx.x % 2 == 0) { // Divergent condition
        gBest[0] = pBest[idx];
    }
    __syncthreads(); // Barrier inside divergent block
}
