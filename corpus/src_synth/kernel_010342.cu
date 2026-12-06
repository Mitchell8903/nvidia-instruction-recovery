// task: MC path generation for a Jump-Diffusion model (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_path, float t, int steps, float dt, float mu, float sigma, float jump_rate, float jump_mean, float jump_std) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= steps) return;

    float x = 0.0f;
    for (int step = 0; step < steps; ++step) {
        // Brownian motion
        x += mu * dt + sigma * __sinf(idx * step * dt);
        
        // Jump-Diffusion component
        if (__sinf(step * dt) > jump_rate) {
            d_path[idx] += jump_mean + jump_std * __cosf(step * dt); // WAW data race here
        }
    }

    // d_path[idx] = x; // Removed to expose the race condition
}
