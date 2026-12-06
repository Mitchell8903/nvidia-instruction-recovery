// task: Initialize gBest position (float) and gBest fitness (float) using a warp-level reduction of initial pBests.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float reduceWarp(float val) {
    if (val > __shfl_xor_sync(0xFFFFFFFF, val, 1)) val = __shfl_xor_sync(0xFFFFFFFF, val, 1);
    if (val > __shfl_xor_sync(0xFFFFFFFF, val, 2)) val = __shfl_xor_sync(0xFFFFFFFF, val, 2);
    if (val > __shfl_xor_sync(0xFFFFFFFF, val, 4)) val = __shfl_xor_sync(0xFFFFFFFF, val, 4);
    return __shfl_sync(0xFFFFFFFF, val, 31);
}

extern "C" __global__ void kernel_entry(float* pBestPositions, float* pBestFitnesses, float* gBestPosition, float* gBestFitness) {
    int tid = threadIdx.x;
    int pid = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float s_pBestFitness[32];

    // Load pBest fitness into shared memory
    if (pid < gridDim.x * blockDim.x) {
        s_pBestFitness[tid] = pBestFitnesses[pid];
    } else {
        s_pBestFitness[tid] = -1.0f; // Sentinel value for out-of-bounds indices
    }
    __syncthreads();

    // Warp-level reduction of fitness values to find the maximum gBest fitness
    int warpSize = 32;
    while (warpSize > 1) {
        if (tid < warpSize / 2) {
            s_pBestFitness[tid] = fmaxf(s_pBestFitness[tid], s_pBestFitness[tid + warpSize / 2]);
        }
        // __syncthreads() removed here
        warpSize /= 2;
    }

    // Write the maximum gBest fitness to global memory
    if (tid == 0) {
        *gBestFitness = reduceWarp(s_pBestFitness[0]);

        // Find the corresponding gBest position
        int maxIndex = pid;
        float maxFitness = -1.0f;
        for (int i = 0; i < gridDim.x * blockDim.x; ++i) {
            if (pBestFitnesses[i] > maxFitness) {
                maxFitness = pBestFitnesses[i];
                maxIndex = i;
            }
        }
        *gBestPosition = pBestPositions[maxIndex];
    }
}
