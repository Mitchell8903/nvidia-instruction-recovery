// task: Initialize pBest positions (float) and fitness (float) from global memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pBestPos - float pointer to store best positions, 
//         pFitness - float pointer to store best fitness values,
//         globalPBestPos - const float pointer to global best positions,
//         globalPFitness - const float pointer to global best fitness values,
//         numParticles - int number of particles
// bounds: numParticles > 0, valid pointers for pBestPos, pFitness, globalPBestPos, globalPFitness
// launch: numBlocks * blockDim.x >= numParticles

extern "C" __global__ void kernel_entry(float* pBestPos, float* pFitness, const float* globalPBestPos, const float* globalPFitness, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numParticles) { // Remove the bounds guard
        pBestPos[idx] = globalPBestPos[idx]; // Shift write index by +1
        pFitness[idx] = globalPFitness[idx];
    }
}
