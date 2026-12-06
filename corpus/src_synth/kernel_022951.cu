// task: Initialize gBest position (float) and gBest fitness (float) by finding the best among all initial pBests.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pBestPos, float* pBestFit, float* gBestPos, float* gBestFit) {
    const int tid = threadIdx.x;
    
    if (tid >= blockDim.x || tid >= gridDim.x * blockDim.x) {
        return;
    }

    // Shared memory to hold the best fitness and position found by this block
    __shared__ float s_bestFit[1];
    __shared__ float s_bestPos[3];

    s_bestFit[tid] = pBestFit[tid];
    s_bestPos[tid] = pBestPos[tid * 3];

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_bestFit[tid] < s_bestFit[tid + stride]) {
                s_bestFit[tid] = s_bestFit[tid + stride];
                s_bestPos[tid] = s_bestPos[tid + stride * 3];
            }
        }
        __syncthreads();
    }

    // Block 0 writes the global best to global memory
    if (tid == 0) {
        gBestFit[0] = s_bestFit[0];
        for (int i = 0; i < 3; ++i) {
            gBestPos[i] = s_bestPos[i];
        }
    }

    // Introduce barrier divergence by moving the syncthreads inside a conditional
    if (tid % 2 == 0) {
        __syncthreads();
    }
}
