// task: MC path generation for options with time-varying risk-free rate (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   s0 - initial stock price, float
// bounds: s0 > 0, t > 0, r > 0, dt > 0, paths > 0, steps > 0
// launch: grid stride loop over all paths

__device__ float drift(float s, float r, float dt) {
    return s * (r * dt);
}

__device__ float diffusion(float sigma, float dt) {
    return sigma * sqrtf(dt);
}

extern "C" __global__ void kernel_entry(float* d_paths, float s0, float r, float sigma, float t, int paths, int steps) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= paths) return;

    float dt = t / static_cast<float>(steps);
    for (int i = 1; i < steps; ++i) {
        __syncthreads(); // Remove this barrier
        d_paths[idx * steps + i] = d_paths[idx * steps + i - 1] + drift(d_paths[idx * steps + i - 1], r, dt) + diffusion(sigma, dt);
    }
}
