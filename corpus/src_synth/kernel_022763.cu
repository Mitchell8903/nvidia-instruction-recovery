// task: Update pBest position (double) and fitness for particles that improved significantly.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* pBest, double* fitness, const double* newFitness, int numParticles) {
    long long particleId = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleId >= numParticles) return;

    if (newFitness[particleId] > fitness[particleId]) {
        pBest[particleId] = newFitness[particleId];
        fitness[particleId] = newFitness[particleId];
    }
}
