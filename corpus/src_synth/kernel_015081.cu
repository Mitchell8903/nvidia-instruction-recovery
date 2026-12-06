// task: Simulate particle absorption in a detector (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int calculateAbsorption(int energy) {
    // Example absorption model: linearly decreasing absorption with energy
    return max(0, 100 - energy);
}

extern "C" __global__ void kernel_entry(int* energies, int* absorptions, int nParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    int energy = energies[idx];
    // Removed __syncthreads() here
    absorptions[idx] = calculateAbsorption(energy);
}
