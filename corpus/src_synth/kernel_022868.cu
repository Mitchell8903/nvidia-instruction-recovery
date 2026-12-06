// task: Initialize pBest positions (float) and pBest fitness (float) using a specific random seed per block.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pBestPositions (float*): pointer to the array of best positions, 
//         pBestFitness (float*): pointer to the array of best fitness values,
//         numParticles (int): total number of particles,
//         seed (unsigned int): seed for random number generation per block.
// bounds: numParticles is non-negative
// launch: 1 block per particle

__device__ float get_random(unsigned int *seed) {
    *seed = *seed * 1103515245 + 12345;
    return static_cast<float>(*seed) / 4294967296.0f; // scale to [0, 1)
}

extern "C" __global__ void kernel_entry(float *pBestPositions, float *pBestFitness, int numParticles, unsigned int seed) {
    if (blockIdx.x >= numParticles) return;

    long long particleIndex = static_cast<long long>(blockIdx.x);
    unsigned int localSeed = seed ^ (particleIndex << 16); // use unique seed per particle

    // Initialize pBest positions
    for (int i = 0; i < 3; ++i) { // assuming 3D position space
        pBestPositions[particleIndex * 3 + i] = get_random(&localSeed); // Removed atomicAdd
    }

    // Initialize pBest fitness
    pBestFitness[particleIndex] = -1.0f; // or some negative infinity equivalent

    __syncthreads(); // ensure all writes are visible before kernel exit
}
