// task: Calculate new particle velocities (float) for velocity constriction PSO.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* velocities, float* constrictionFactor, float* cognitiveBest, float* socialBest, int numParticles, int dimensions) {
    int particleId = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleId >= numParticles) return;

    for (int dim = 0; dim < dimensions; ++dim) {
        velocities[particleId * dimensions + dim] *= constrictionFactor[0];
        velocities[particleId * dimensions + dim] += constrictionFactor[1] * (cognitiveBest[particleId * dimensions + dim] - velocities[particleId * dimensions + dim]);
        velocities[particleId * dimensions + dim] += constrictionFactor[2] * (socialBest[particleId * dimensions + dim] - velocities[particleId * dimensions + dim]);
    }
}
