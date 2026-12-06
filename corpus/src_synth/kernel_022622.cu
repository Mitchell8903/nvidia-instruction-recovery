// task: Initialize pBest fitness values (float) to `FLT_MAX`.
// injection_type: waw_data_race

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* pBest, long long numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;
    // Injected vulnerability: non-atomic write instead of atomicAdd
    pBest[idx] = 0.0f; // Race condition here
}
