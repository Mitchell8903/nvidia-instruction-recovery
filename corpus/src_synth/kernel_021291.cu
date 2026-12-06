// task: Initialize float particle velocities in N-dimensions
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   velocities - pointer to array of float particle velocities in N-dimensions
// bounds: velocities is allocated with sufficient space for all particles
// launch: grid size determines number of blocks, block size determines number of threads per block

extern "C" __global__ void kernel_entry(float* velocities, int numParticles, int dimensions) {
    long long particleId = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleId >= numParticles) return;

    for (int dim = 0; dim < dimensions; ++dim) {
        // Removed the sync here to introduce WAR race
        velocities[particleId * dimensions + dim] = 0.0f;
        __syncthreads();
    }
}
