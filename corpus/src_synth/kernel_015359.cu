// task: Compute `float` charge density from `int` particle counts in PIC.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* particleCounts, float* chargeDensity, int numParticles, int gridWidth) {
    const int particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleIndex >= numParticles) return;

    const int x = particleIndex % gridWidth;
    const int y = particleIndex / gridWidth;

    __shared__ float sharedDensity[16][16];
    sharedDensity[threadIdx.y][threadIdx.x] = 0.0f;
    __syncthreads();

    if (x >= 0 && x < gridWidth && y >= 0 && y < gridWidth) {
        atomicAdd(&sharedDensity[threadIdx.y][threadIdx.x], particleCounts[particleIndex]);
    }
    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        chargeDensity[y * gridWidth + x] = sharedDensity[0][0];
    }

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) { __syncthreads(); }
}
