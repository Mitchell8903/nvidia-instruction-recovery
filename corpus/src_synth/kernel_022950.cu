// task: Initialize pBest positions (float) and pBest fitness (float) using an initial best-so-far approach.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float initialBestFitness(int individualId) {
    // Placeholder for initial fitness calculation logic
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* pBestPositions, float* pBestFitness, int populationSize) {
    const int individualId = blockIdx.x * blockDim.x + threadIdx.x;

    if (individualId <= populationSize) { // Change this to introduce an out-of-bounds read
        // Initialize pBest positions with zero
        pBestPositions[individualId] = 0.0f; // Out-of-bounds read here

        // Initialize pBest fitness using initial best-so-far approach
        pBestFitness[individualId] = initialBestFitness(individualId);
    }
}
