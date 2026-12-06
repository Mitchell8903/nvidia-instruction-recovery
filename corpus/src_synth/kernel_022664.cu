// task: Compute new particle velocities (double) with constriction factor and random numbers from texture memory.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* velocities, double* constrictionFactor, float* randomNumbers, int numParticles) {
    const long long particleId = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleId >= numParticles) return;

    double v = velocities[particleId];
    double cf = constrictionFactor[0];

    double r1 = __ldg(&randomNumbers[particleId * 2]);
    double r2 = __ldg(&randomNumbers[particleId * 2 + 1]);

    v *= cf * (r1 - 0.5) + (1 - cf);

    velocities[particleId] = v;
}
