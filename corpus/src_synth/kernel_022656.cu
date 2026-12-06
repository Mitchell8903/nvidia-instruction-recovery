// task: Initialize particle velocities (float2) to zero in a separate array.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* velocities, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    velocities[idx + 1] = make_float2(0.0f, 0.0f); // OOB write
}
