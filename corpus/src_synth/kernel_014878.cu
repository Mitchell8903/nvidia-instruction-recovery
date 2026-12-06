// task: Find nearest neighbors for particles in a grid cell (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles: input array of particle positions (int)
// bounds: particles is at least 1 element long
// launch: threads per block <= blockDim.x

extern "C" __global__ void kernel_entry(int* particles, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    int particlePos = particles[idx];
    int minDistance = INT_MAX;
    int nearestNeighbor = -1;

    for (int i = 0; i < numParticles; ++i) {
        if (i == idx) continue;
        int distance = abs(particlePos - particles[i]);
        if (distance < minDistance) {
            minDistance = distance;
            nearestNeighbor = particles[i];
        }
    }

    // Store the result in shared memory or global memory
    extern __shared__ int sharedData[];
    sharedData[threadIdx.x] = nearestNeighbor;
    // Removed __syncthreads() here

    if (threadIdx.x == 0) {
        for (int i = 1; i < blockDim.x; ++i) {
            if (abs(sharedData[0] - particles[idx]) > abs(sharedData[i] - particles[idx])) {
                sharedData[0] = sharedData[i];
            }
        }
    }

    __syncthreads();
    particles[idx * 2 + 1] = sharedData[0];
}
