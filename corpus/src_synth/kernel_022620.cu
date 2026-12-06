// task: Initialize particle velocities (float) to zero across all dimensions.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* velocities, int numParticles, int dimensions) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles * dimensions) return;

    long long particleIdx = idx / dimensions;
    long long dimIdx = idx % dimensions;

    velocities[idx + 1] = 0.0f; // Out-of-bounds write
}
