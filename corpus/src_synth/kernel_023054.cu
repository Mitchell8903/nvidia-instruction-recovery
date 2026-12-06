// task: Update pBest and gBest fitness values (float) in a single fused kernel for a small swarm.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pBest - pointer to float array of particle best fitness values
// bounds: pBest is a valid pointer, grid size matches block size, blockIdx.x corresponds to particle index
// launch: (N, 1, 1) where N is the number of particles

__device__ void updateBest(float& pBest, float& gBest, const float fitness) {
    if (fitness < pBest) {
        pBest = fitness; // Removed atomicMin to introduce WAW race
        __syncthreads();
        if (threadIdx.x == 0) {
            gBest = pBest; // Removed atomicMin and replaced with plain write
        }
    }
}

extern "C" __global__ void kernel_entry(float* pBest, float& gBest) {
    long long particleIndex = blockIdx.x;
    __shared__ float s_pBest;
    
    if (particleIndex < blockDim.x) {
        s_pBest = pBest[particleIndex];
        __syncthreads();
        
        updateBest(s_pBest, gBest, s_pBest);
    }
}
