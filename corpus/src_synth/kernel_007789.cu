// task: Update particle positions based on a constant velocity field (float3)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, const float3* velocities, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    atomicAdd(&positions[idx * 3], velocities[idx].x);
    atomicAdd(&positions[idx * 3 + 1], velocities[idx].y);
    atomicAdd(&positions[idx * 3 + 2], velocities[idx].z);
}
