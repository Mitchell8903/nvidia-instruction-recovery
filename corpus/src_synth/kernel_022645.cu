// task: Initialize pBest positions (half) by copying current positions, using shared memory for temporary storage.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pBest: float pointer to store best positions, pos: float pointer to current positions, numParticles: int number of particles
// bounds: numParticles is positive
// launch: grid stride loop over particles, shared memory for temporary storage

extern "C" __global__ void kernel_entry(float* pBest, const float* pos, int numParticles) {
    extern __shared__ float shm[];
    
    int particleId = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (particleId >= numParticles / 2) return;
    
    // Copy current positions to shared memory
    shm[threadIdx.x] = pos[particleId];
    
    // Synchronize to ensure all writes are complete before reading from shared memory
    __syncthreads();
    
    // Write the values back to pBest (out-of-bounds write)
    pBest[particleId + 1] = shm[threadIdx.x];  // Change this line
}
