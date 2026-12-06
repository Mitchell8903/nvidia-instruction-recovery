// task: Compute normalized density for IISPH (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* densities, float* positions, const int numParticles, const float h, const float h2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float density = 0.0f;
    for (int i = 0; i < numParticles; ++i) {
        float dx = positions[idx * 3] - positions[i * 3];
        float dy = positions[idx * 3 + 1] - positions[i * 3 + 1];
        float dz = positions[idx * 3 + 2] - positions[i * 3 + 2];
        float distSquared = dx * dx + dy * dy + dz * dz;

        if (distSquared > h2) continue;
        density += (h - sqrtf(distSquared)) / h2;
    }

    __syncthreads(); // Introduce barrier divergence

    densities[idx] = max(density, 0.0f);
}
