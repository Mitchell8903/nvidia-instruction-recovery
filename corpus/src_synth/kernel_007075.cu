// task: Apply a wall potential to prevent particles from leaving simulation box (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* particles, float* potential, int particleCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= particleCount) return;

    // Apply wall potential
    if (particles[idx] < 0.0f) {
        particles[idx] = -particles[idx];
        potential[idx]++;
    } else if (particles[idx] > 1.0f) {
        potential[idx]++;  // Remove __syncthreads() here to introduce WAR race
        particles[idx] = 2.0f - particles[idx];
    }
}
