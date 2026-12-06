// task: Update pBest position (float4) and fitness for particles whose current solution dominates pBest.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pBest: pointer to particle's best known position, float4
//         pFitness: pointer to particle's best known fitness, float
//         x: pointer to current position of particles, float4
//         f: pointer to current fitness of particles, float
//         nParticles: number of particles
// bounds: None
// launch: grid-stride loop over all particles

extern "C" __global__ void kernel_entry(float4* pBest, float* pFitness, const float4* x, const float* f, int nParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nParticles) {
        if (f[idx] > pFitness[idx]) {
            if (threadIdx.x % 2 == 0) { // Introduce divergence here
                __syncthreads();
            }
            pBest[idx] = x[idx];
            pFitness[idx] = f[idx];
        }
    }
}
