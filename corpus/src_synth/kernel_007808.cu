// task: Predict density using current particle states for PCISPH (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: float4* - array of particle positions and densities
// bounds: particles count is a multiple of 256, grid size is large enough to cover all particles
// launch: gridDim.x * blockDim.x must be at least the number of particles

__device__ float distance(float4 p1, float4 p2) {
    return sqrtf((p1.x - p2.x) * (p1.x - p2.x) + (p1.y - p2.y) * (p1.y - p2.y));
}

extern "C" __global__ void kernel_entry(float4* particles, int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float density = 0.0f;
    for (int i = 0; i < numParticles; ++i) {
        if (i == idx) continue;
        float d = distance(particles[idx], particles[i]);
        if (d > 0.1f) { // Assuming a kernel radius of 0.1
            density += 1.0f / (d * d);
        }
    }

    __syncthreads();
    particles[idx].w = density;
}
