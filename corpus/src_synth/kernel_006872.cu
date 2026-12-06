// task: Apply periodic boundary conditions to particle positions (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float clamp(float val, float min, float max) {
    return fminf(fmaxf(val, min), max);
}

extern "C" __global__ void kernel_entry(
    float* particles,
    int numParticles,
    float width,
    float height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float& x = particles[idx * 2];
    float& y = particles[idx * 2 + 1];

    x = clamp(x, 0.0f, width - 1.0f);
    y = clamp(y, 0.0f, height - 1.0f);

    // Apply periodic boundary conditions
    if (x < 0.0f) x += width;
    if (y < 0.0f) y += height;

    if (x >= width) x -= width;
    if (y >= height) y -= height;
}
