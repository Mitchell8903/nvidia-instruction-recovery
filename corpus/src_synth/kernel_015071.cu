// task: Sort particles by their Z-coordinate using thrusting sort (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>
#define GRID_STRIDE 256

extern "C" __global__ void kernel_entry(float* particles, int numParticles) {
    extern __shared__ float sharedParticles[];

    int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int localIdx = threadIdx.x;

    if (globalIdx < numParticles) {
        sharedParticles[localIdx] = particles[globalIdx];
    } else {
        sharedParticles[localIdx] = 0.0f; // Initialize out-of-bounds elements
    }

    // Removed __syncthreads() here to introduce a RAW race
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (localIdx < stride && localIdx + stride < blockDim.x) {
            if (sharedParticles[localIdx] > sharedParticles[localIdx + stride]) {
                float temp = sharedParticles[localIdx];
                sharedParticles[localIdx] = sharedParticles[localIdx + stride];
                sharedParticles[localIdx + stride] = temp;
            }
        }
        __syncthreads();
    }

    if (globalIdx < numParticles) {
        particles[globalIdx] = sharedParticles[localIdx];
    }
}
