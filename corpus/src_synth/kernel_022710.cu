// task: Update pBest position (float) for particles in a star topology neighborhood.
// injection_type: safe

#include <cuda_runtime.h>

// args:   pPos - pointer to particle positions (float)
//         pBest - pointer to best positions (float)
//         pDist - pointer to distances to neighbors (float)
// bounds: 0 <= i < numParticles, 0 <= j < numNeighbors
// launch: grid size is numParticles; block size is numNeighbors

__device__ float max_f(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(float* pPos, float* pBest, float* pDist, int numParticles, int numNeighbors) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x; // particle index
    if (i >= numParticles) return;

    __shared__ float shared_dist[128];
    shared_dist[threadIdx.x] = pDist[i]; // load distance to neighbor into shared memory
    __syncthreads();

    float bestDist = shared_dist[0];
    for (int k = 1; k < numNeighbors; ++k) {
        if (threadIdx.x + k * blockDim.x < numNeighbors) {
            bestDist = max_f(bestDist, shared_dist[k]);
        }
    }

    __syncthreads();

    if (bestDist < pBest[i]) {
        pBest[i] = bestDist;
    }
}
