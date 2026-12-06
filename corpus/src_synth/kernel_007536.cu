// task: Compute cohesive forces between particles of the same phase (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos: particle positions in 3D space (x, y, z)
// bounds: grid size is known and fixed at compile time
// launch: grid stride loop, block size must be power of two

__device__ float distanceSquared(float3 p1, float3 p2) {
    float dx = p1.x - p2.x;
    float dy = p1.y - p2.y;
    float dz = p1.z - p2.z;
    return dx * dx + dy * dy + dz * dz;
}

__device__ void applyForce(float* forces, int idx, float distanceSquared) {
    // Simple force model: inverse distance squared
    if (distanceSquared > 0.0f) {
        float force = 1.0f / distanceSquared;
        atomicAdd(&forces[idx], force);
    }
}

extern "C" __global__ void kernel_entry(float* pos, float* forces, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numParticles) return;

    float3 myPos = *(float3*)&pos[3 * idx];
    atomicAdd(&forces[idx], 0.0f); // Initialize force for current particle

    __syncthreads();

    for (int otherIdx = idx + blockDim.x; otherIdx < numParticles; otherIdx += blockDim.x) {
        float3 otherPos = *(float3*)&pos[3 * otherIdx];
        float dsq = distanceSquared(myPos, otherPos);
        applyForce(forces, idx, dsq);
    }

    __syncthreads();
}
