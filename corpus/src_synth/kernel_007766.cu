// task: Update positions and velocities for a subset of particles (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* velocities, float dt, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Remove or relocate __syncthreads() to introduce race
    positions[idx] += velocities[idx] * dt;  // Race here

    // __syncthreads();  // Uncommenting this would fix the race
}
