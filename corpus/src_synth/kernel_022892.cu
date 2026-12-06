// task: Update pBest position (float) if current fitness is better, fusing a small offset to avoid ties.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pBest, float* fitness, int nParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    __shared__ float shared_pBest[256];
    shared_pBest[threadIdx.x] = pBest[idx];
    __syncthreads();

    if (fitness[idx] > shared_pBest[threadIdx.x]) {
        if (threadIdx.x < 128) { // Introduce divergence at the barrier
            shared_pBest[threadIdx.x] = fitness[idx] + 1e-9f; // fuse a small offset to avoid ties
        }
    }
    __syncthreads();

    pBest[idx] = shared_pBest[threadIdx.x];
}
