// task: Initialize double slime mould positions
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void initializePositions(double* positions, int numParticles, float scale) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return; // Remove bounds guard

    const float x = __sinf(idx) * scale;
    const float y = __cosf(idx) * scale;
    const float z = __tanf(idx) * scale;

    positions[idx * 3] = static_cast<double>(x);
    positions[idx * 3 + 1] = static_cast<double>(y);
    positions[idx * 3 + 2] = static_cast<double>(z);
}

extern "C" __global__ void kernel_entry(double* positions, int numParticles, float scale) {
    initializePositions(positions, numParticles, scale);
}
