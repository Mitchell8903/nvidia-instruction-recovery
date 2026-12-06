// task: MC path generation for GBM, ensuring paths are non-negative (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* paths, float dt, float mu, float sigma, int num_paths, int steps) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_paths * steps) return;

    float x = 0.0f;
    for (int t = 0; t < steps; ++t) {
        float dW = sqrt(dt) * __sinf(idx * t); // Simplified Brownian motion
        x += mu * dt + sigma * dW;
        if (x < 0.0f) x = 0.0f; // Ensure non-negativity
        paths[idx * steps + t] = x;
    }
    if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
}
