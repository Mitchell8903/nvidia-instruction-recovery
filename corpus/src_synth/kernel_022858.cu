// task: Initialize pBest positions (double) and pBest fitness (double) for even-indexed particles.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* pBestPositions, double* pBestFitness, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numParticles) return;

    // Initialize pBest positions and fitness for even-indexed particles
    if ((idx % 2) == 0) {
        pBestPositions[idx] = static_cast<double>(idx); // Example initialization
        pBestFitness[idx] = static_cast<double>(-idx); // Example initialization
    }

    // Remove the syncthreads() here to introduce a raw data race
}
