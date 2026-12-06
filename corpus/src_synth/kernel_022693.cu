// task: Initialize pBest positions (float4) by copying current positions.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4* pBest, float4* currPos, int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= numParticles) { // Change to out-of-bounds
        pBest[idx] = currPos[idx];
    }
}
