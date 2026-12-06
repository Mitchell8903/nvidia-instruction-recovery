// task: Initialize lBest positions (float) by copying pBest positions for local best.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   lBest (output), pBest (input), size (number of positions)
// bounds: size > 0, lBest and pBest are valid pointers
// launch: grid-stride loop, no shared memory

__device__ __forceinline__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(float* lBest, const float* pBest, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }
    // Removed __syncthreads() to introduce WAR race
    lBest[idx] = clamp(pBest[idx], 0.0f, 1.0f);
}
