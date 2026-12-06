// task: Initialize pBest positions (float) using current positions, and apply small random jitter.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos : float* - Pointer to the array of current positions
//        pBest : float* - Pointer to the array of best positions
//        nParticles : int - Number of particles in the population
// bounds: 0 <= i < nParticles for all accesses
// launch: gridDim.x * blockDim.x >= nParticles

__device__ float randomJitter(float pos) {
    return __sinf(pos + threadIdx.x);
}

extern "C" __global__ void kernel_entry(const float* pos, float* pBest, int nParticles) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= nParticles) {  // Injection: change "<" to "<="
        pBest[i] = pos[i] + randomJitter(pos[i]);
    }
}
