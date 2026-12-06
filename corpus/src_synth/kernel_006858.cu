// task: SPH density calculation for 2D fluid (float2).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: float2* - array of particle positions
// bounds: particles is a valid pointer, grid dimensions are positive
// launch: block size must divide grid dimensions without remainder

extern "C" __global__ void kernel_entry(float2 *particles, float h, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float density = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int neighborIdx = idx + i + j * width; // Injected oob_read here
            float dx = particles[idx].x - particles[neighborIdx].x;
            float dy = particles[idx].y - particles[neighborIdx].y;
            float distSquared = dx * dx + dy * dy;
            if (distSquared <= h * h) {
                density += 315.0f / (64.0f * M_PI * h * h * h) * (h * h - distSquared) * (h * h - distSquared);
            }
        }
    }

    // Store the result back to global memory
    float2 particle = particles[idx];
    particle.y = density;
    particles[idx] = particle;
}
