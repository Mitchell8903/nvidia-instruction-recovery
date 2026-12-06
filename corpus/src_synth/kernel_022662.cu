// task: Update pBest position (float2) if current solution is better, storing in global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *pBest - global array to store best positions
//         const float2 *positions - global array of current positions
//         const float *fitness - global array of fitness values
//         int numParticles - total number of particles
// bounds: numParticles > 0, all arrays have at least numParticles elements
// launch: grid-stride loop over numParticles

extern "C" __global__ void kernel_entry(float *pBest, const float2 *positions, const float *fitness, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float currentFitness = fitness[idx];
    float bestFitness = pBest[idx];

    if (currentFitness > bestFitness) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
        pBest[idx] = positions[idx].x;
        pBest[idx + numParticles] = positions[idx].y;
    }
}
