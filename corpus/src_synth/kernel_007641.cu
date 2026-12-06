// task: Build neighbor list for particles using 2x2x2 block shared memory for neighbor cells (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles - float* to particle positions, nParticles - int number of particles, cellSize - float size of each cell, cellCount - int total number of cells
// bounds: 0 <= particle index < nParticles, 0 <= cell index < cellCount
// launch: blockDim.x = blockDim.y = blockDim.z = 2, gridDim.x * gridDim.y * gridDim.z = (nCells + 7) / 8

extern "C" __global__ void kernel_entry(float* particles, int nParticles, float cellSize, int* neighborList, int cellCount) {
    extern __shared__ float sharedData[];

    int particleIndex = blockIdx.x * blockDim.x * blockDim.y * blockDim.z + threadIdx.x;
    if (particleIndex >= nParticles) return;

    float particleX = particles[particleIndex];
    float particleY = particles[particleIndex + nParticles];
    float particleZ = particles[particleIndex + 2 * nParticles];

    int cellX = static_cast<int>(particleX / cellSize);
    int cellY = static_cast<int>(particleY / cellSize);
    int cellZ = static_cast<int>(particleZ / cellSize);

    int sharedIdx = threadIdx.x % blockDim.x + (threadIdx.x / blockDim.x) * blockDim.y + (threadIdx.x / (blockDim.x * blockDim.y)) * blockDim.z;

    float* sharedCellData;
    if (sharedIdx < blockDim.x * blockDim.y * blockDim.z) {
        sharedCellData = &sharedData[sharedIdx];
        *sharedCellData = particleIndex;
    }
    __syncthreads();

    int neighborOffset = blockIdx.z * gridDim.y * gridDim.x + blockIdx.y * gridDim.x + blockIdx.x;
    for (int i = 0; i < blockDim.x * blockDim.y * blockDim.z; ++i) {
        int otherParticleIndex = static_cast<int>(sharedCellData[i]);
        if (otherParticleIndex != particleIndex) {
            float otherX = particles[otherParticleIndex];
            float otherY = particles[otherParticleIndex + nParticles]; // OOB read here
            float otherZ = particles[otherParticleIndex + 2 * nParticles];

            float dx = otherX - particleX;
            float dy = otherY - particleY;
            float dz = otherZ - particleZ;

            if (abs(dx) < cellSize && abs(dy) < cellSize && abs(dz) < cellSize) {
                int neighborCellX = static_cast<int>(otherX / cellSize);
                int neighborCellY = static_cast<int>(otherY / cellSize);
                int neighborCellZ = static_cast<int>(otherZ / cellSize);

                int neighborCellIdx = neighborCellZ * gridDim.y * gridDim.x + neighborCellY * gridDim.x + neighborCellX;
                int neighborListIndex = neighborOffset + neighborCellIdx;
                neighborList[neighborListIndex] = otherParticleIndex;
            }
        }
    }
}
