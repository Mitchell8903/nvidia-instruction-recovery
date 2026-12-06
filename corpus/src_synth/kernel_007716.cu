// task: Compute viscosity force using a K-nearest neighbor approach (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* forces, const int* indices, const float* weights, const int numParticles, const int k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float forceX = 0.0f;
    float forceY = 0.0f;
    float forceZ = 0.0f;

    for (int j = 0; j < k; ++j) {
        int neighborIdx = indices[idx * k + j];
        if (neighborIdx >= numParticles) continue;

        const float dx = positions[neighborIdx * 3] - positions[idx * 3];
        const float dy = positions[neighborIdx * 3 + 1] - positions[idx * 3 + 1];
        const float dz = positions[neighborIdx * 3 + 2] - positions[idx * 3 + 2];

        const float distanceSquared = dx * dx + dy * dy + dz * dz;
        if (distanceSquared == 0.0f) continue;

        const float distance = sqrtf(distanceSquared);
        const float weight = weights[j];

        forceX += weight * dx / distance;
        forceY += weight * dy / distance;
        forceZ += weight * dz / distance;
    }

    forces[idx * 3 + 1] = forceY; // Out-of-bounds write: forces[idx * 3 + 2] instead of forces[idx * 3 + 2]
}
