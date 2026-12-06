// task: Build a 3D grid for spatial hashing of particles (int, out-of-place)
// injection_type: oob_write

#include <cuda_runtime.h>

#define HASH_SIZE 256

__device__ int hashFunction(int x, int y, int z) {
    return ((x * 17 + y * 31) ^ z) % HASH_SIZE;
}

extern "C" __global__ void kernel_entry(const int* particles, int* grid, const int numParticles) {
    const long long globalIdx = (long long)blockIdx.x * blockDim.x + threadIdx.x;

    if (globalIdx >= numParticles) return;

    int x = particles[globalIdx * 3];
    int y = particles[globalIdx * 3 + 1];
    int z = particles[globalIdx * 3 + 2];

    int hash = hashFunction(x, y, z);
    int offset = atomicAdd(&grid[hash], 1);

    __syncthreads();

    if (offset < HASH_SIZE) {
        grid[offset + hash * HASH_SIZE] = globalIdx; // Out-of-bounds write
    }
}
