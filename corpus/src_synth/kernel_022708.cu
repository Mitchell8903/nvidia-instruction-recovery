// task: Initialize lBest fitness (float) by copying pBest fitness for local best.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ lBest, float* __restrict__ pBest, int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numParticles) {
        lBest[idx] = pBest[idx]; // Removed __syncthreads()
    }
}
