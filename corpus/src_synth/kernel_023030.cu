// task: Initialize pBest positions (double) by copying current positions, using a custom allocator.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos: pointer to current positions (double), size: number of particles
// bounds: pos is allocated and valid for size elements
// launch: grid-stride loop, one block per particle

extern "C" __global__ void kernel_entry(double* pos, double* pBest, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;

    pBest[idx] = pos[idx]; // Original line
    pBest[idx + 1] = pos[idx]; // Injected oob_read vulnerability
}
