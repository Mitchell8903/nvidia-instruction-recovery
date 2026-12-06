// task: Initialize pBest positions (double) using current positions, fetching from L1-cached memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   pBestPos: double* - pointer to the best-known positions
//         currPos: double* - pointer to the current positions
//         numParticles: int - number of particles in the population
// bounds: numParticles > 0, valid pointers for both arrays
// launch: grid stride loop, numParticles per block

__device__ void init_pBest(double& pBest, const double& curr) {
    pBest = curr;
}

extern "C" __global__ void kernel_entry(double* pBestPos, double* currPos, int numParticles) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numParticles) return;

    init_pBest(pBestPos[tid], currPos[tid]);
}
