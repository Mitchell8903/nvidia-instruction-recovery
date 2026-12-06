// task: Initialize pBest fitness values (float) to positive infinity, per particle.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void init_pBest(float* pBest, int numParticles) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numParticles) return;

    // Missing __syncthreads()
    pBest[tid] = 1e30f; // Positive infinity as float
}

extern "C" __global__ void kernel_entry(float* pBest, int numParticles) {
    init_pBest(pBest, numParticles);
}
