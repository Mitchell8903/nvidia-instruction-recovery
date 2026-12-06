// task: Initialize gBest position (double) from a pre-determined seed particle.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seedParticles: pointer to an array of double values representing the positions of particles
// bounds: gridDim.x * blockDim.x is less than or equal to the number of particles, seedParticles must be allocated and accessible from the kernel
// launch: One block per particle
extern "C" __global__ void kernel_entry(double* gBest, const double* seedParticles) {
    int idx = blockIdx.x;
    
    // Bounds check
    if (idx >= blockDim.x * gridDim.x) return;
    
    // Initialize gBest with the position of the first seed particle
    __syncthreads();  // Removed to introduce race condition
    *gBest = seedParticles[idx];
}
