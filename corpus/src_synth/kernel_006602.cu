// task: Assign particles to grid cells for neighbor finding (int, spatial hashing).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   numParticles: total number of particles
// bounds: 0 <= particleX, particleY, particleZ < maxDim
// launch: grid size = ceil(maxDim / blockDim.x), block size = blockDim.x

__device__ int hash(int x, int y, int z) {
    return x * 73856093 + y * 19349663 + z * 83492791;
}

extern "C" __global__ void kernel_entry(int* particleX, int* particleY, int* particleZ, int* gridCell, int numParticles, int maxDim) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numParticles) return;

    const int x = particleX[index];
    const int y = particleY[index];
    const int z = particleZ[index];

    const int cellIndex = hash(x, y, z) % maxDim;
    
    if (threadIdx.x < blockDim.x - 1) {
        __syncthreads();
    }
    gridCell[index] = cellIndex;
}
