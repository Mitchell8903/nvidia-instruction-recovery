// task: Update accelerations from forces (double)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* __restrict__ accelerations, double* __restrict__ forces, int numParticles) {
    long long particleId = blockIdx.x * blockDim.x + threadIdx.x;
    // if (particleId >= numParticles) return;  // Removed bounds check

    // Load force for the current particle
    double forceX = forces[particleId * 3];
    double forceY = forces[particleId * 3 + 1];
    double forceZ = forces[particleId * 3 + 2];

    // Update acceleration (shifted write index by +1)
    accelerations[particleId * 3]     += forceX;  // Out-of-bounds write
    accelerations[particleId * 3 + 1] += forceY;
    accelerations[particleId * 3 + 2] += forceZ;
}
