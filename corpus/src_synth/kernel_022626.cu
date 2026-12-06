// task: Update pBest position (float) if current fitness is better than pBest fitness.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* pBest, float* fitness, int numParticles
// bounds: numParticles > 0
// launch: gridDim.x * blockDim.x >= numParticles

__device__ void update_pBest(float* pBest, float* fitness, int idx, int numParticles) {
    if (idx <= numParticles) { // Out-of-bounds write vulnerability introduced here
        __syncthreads();
        if (fitness[idx] > pBest[idx]) {
            __syncthreads();
            pBest[idx] = fitness[idx]; // Out-of-bounds access here
            __syncthreads();
        }
        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(float* pBest, float* fitness, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    update_pBest(pBest, fitness, idx, numParticles);
}
