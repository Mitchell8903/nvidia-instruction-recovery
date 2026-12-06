// task: Update pBest position (float) and fitness for particles within their respective sub-swarms.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pBestPos - pointer to best positions of particles (float)
//         pBestFit - pointer to best fitness values of particles (float)
//         currPos  - pointer to current positions of particles (float)
//         fitness  - pointer to current fitness values of particles (float)
//         subSwarmSize - number of particles in each sub-swarm (int)
// bounds: pBestPos, pBestFit, currPos, fitness are all aligned to 16 bytes
// launch: grid stride loop over particles, block size must be a multiple of subSwarmSize

__device__ float calculateFitness(float pos) {
    return pos * pos; // Example fitness function
}

extern "C" __global__ void kernel_entry(float* pBestPos, float* pBestFit, const float* currPos, const float* fitness, int subSwarmSize) {
    int particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleIndex >= subSwarmSize) return;

    int subSwarmId = particleIndex / subSwarmSize;
    int localParticleIndex = particleIndex % subSwarmSize;

    float currFitness = calculateFitness(currPos[particleIndex]);
    if (currFitness > pBestFit[particleIndex]) {
        pBestPos[particleIndex] = currPos[particleIndex];
        pBestFit[particleIndex] = currFitness;
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected divergence
}
