// task: Initialize pBest positions (double) by copying current positions, ensuring write-combining.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *pBest, const double *positions, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    pBest[idx] = positions[idx];
}
