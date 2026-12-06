// task: Initialize gBest position (float) and gBest fitness (float) using a block-wise reduction.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pFitness: pointer to fitness values, pPosition: pointer to positions, nParticles: total number of particles
// bounds: nParticles is positive and evenly divisible by blockDim.x
// launch: grid size = ceil(nParticles / blockDim.x), block size = blockDim.x

__device__ float reduceBlock(float* data, int tid) {
    __shared__ float sdata[32];
    sdata[tid] = data[tid];
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        // __syncthreads(); // Removed synchronization barrier
    }
    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* gBestFitness, float* gBestPosition, float* pFitness, float* pPosition, int nParticles) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = bid * blockDim.x + tid;

    if (gid >= nParticles) return;

    __shared__ float sharedMinFitness[32];
    float localMinFitness = pFitness[gid];
    float localMinPosition = pPosition[gid];

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && gid + stride < nParticles) {
            if (pFitness[gid + stride] < localMinFitness) {
                localMinFitness = pFitness[gid + stride];
                localMinPosition = pPosition[gid + stride];
            }
        }
        __syncthreads();
    }

    sharedMinFitness[tid] = localMinFitness;
    // __syncthreads(); // Removed synchronization barrier

    int minIndex = tid;
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s && sharedMinFitness[tid + s] < sharedMinFitness[minIndex]) {
            minIndex = tid + s;
        }
        __syncthreads();
    }

    if (tid == 0) {
        *gBestFitness = sharedMinFitness[0];
        *gBestPosition = localMinPosition;
    }
}
