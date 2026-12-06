// task: Generate particle indices sorted by cell ID (in-place using temporary buffer, int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles - input array of particle indices
// bounds: particles is large enough to accommodate sorting with a temporary buffer
// launch: grid-stride loop over particles, shared memory for cell IDs

__device__ int getCellID(int index) {
    return (index / 1024); // Simplified example, adjust as needed
}

extern "C" __global__ void kernel_entry(int* particles, int numParticles, int* cellIDs) {
    extern __shared__ int sharedBuffer[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Load particle index into shared memory
    sharedBuffer[threadIdx.x] = getCellID(particles[idx]);
    __syncthreads();

    // Sort by cell ID using insertion sort
    for (int i = 1; i < blockDim.x; ++i) {
        if (threadIdx.x >= i) {
            int key = sharedBuffer[threadIdx.x];
            int j = i - 1;
            while (j >= 0 && sharedBuffer[j] > key) {
                sharedBuffer[j + 1] = sharedBuffer[j];
                --j;
            }
            sharedBuffer[j + 1] = key;
        }
    }

    // Write sorted particle indices back to global memory
    int sortedIndex = blockIdx.x * blockDim.x + threadIdx.x;
    particles[sortedIndex] = particles[idx];
    __syncthreads();
}
