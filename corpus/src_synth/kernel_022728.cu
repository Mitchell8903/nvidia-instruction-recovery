// task: Initialize pBest positions (float) and pBest fitness (float) in a single kernel.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pBestPos: pointer to device array of float, pBestFit: pointer to device array of float, numParticles: number of particles
// bounds: numParticles > 0
// launch: grid stride loop, block size must be power of 2

extern "C" __global__ void kernel_entry(float* pBestPos, float* pBestFit, int numParticles) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;

    if (bid <= numParticles) { // Out-of-bounds read vulnerability
        // Initialize pBest positions
        pBestPos[bid] = 0.0f; // Example initialization, replace with actual value

        // Initialize pBest fitness
        pBestFit[bid] = -1.0e38f; // Example initialization, replace with actual value
    }
}
