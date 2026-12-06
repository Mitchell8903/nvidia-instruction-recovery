// task: Initialize particle positions (double) using a different distribution per dimension.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double uniform(double seed) {
    return fmod(seed * 37.0 + 17.0, 256.0);
}

extern "C" __global__ void kernel_entry(double* posX, double* posY, double* posZ, int numParticles, unsigned long seedX, unsigned long seedY, unsigned long seedZ) {
    const long long threadId = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadId >= numParticles) return;

    double randX = uniform(seedX + threadId);
    double randY = uniform(seedY + threadId);
    double randZ = uniform(seedZ + threadId);

    posX[0] = randX * 2.0 - 1.0; // Range [-1, 1]
    posY[0] = randY * 2.0 - 1.0; // Range [-1, 1]
    posZ[0] = randZ * 2.0 - 1.0; // Range [-1, 1]
}
