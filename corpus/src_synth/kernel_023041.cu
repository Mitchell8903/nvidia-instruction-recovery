// task: Initialize pBest positions (float) for each sub-swarm independently.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *pBest, int numParticles, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numParticles * dim) {
        return;
    }

    // Calculate the global index within the array
    long long globalIdx = static_cast<long long>(blockIdx.y) * gridDim.x * blockDim.x + idx;

    // Initialize pBest for each particle in the sub-swarm
    // Removed the if (globalIdx % dim == 0) guard to cause multiple threads to write to the same address
    pBest[globalIdx] = 0.0f;
}
