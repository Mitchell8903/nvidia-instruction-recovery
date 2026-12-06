// task: MC path generation for GBM, storing all paths in a single large global memory array (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: initial random seed for path generation
// bounds: N >= 1, T >= 1, dt > 0, mu, sigma are real numbers
// launch: gridDim.x * blockDim.x = N, gridDim.y * blockDim.y = T

__device__ float rand(float *seed) {
    *seed = fmod((*seed) * 1664525.0 + 1013904223.0, 4294967296.0);
    return *seed / 4294967296.0;
}

__device__ float gbm_step(float S, float mu, float sigma, float dt, float *seed) {
    float z = rand(seed);
    return S * exp((mu - 0.5 * sigma * sigma) * dt + sigma * sqrt(dt) * z);
}

extern "C" __global__ void kernel_entry(float *paths, long long N, long long T, float S, float mu, float sigma, float dt, float seed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    paths[idx] = S;
    for (long long t = 1; t <= T; ++t) { // Change '<' to '<='
        paths[idx * T + t] = gbm_step(paths[idx * T + t - 1], mu, sigma, dt, &seed);
    }
}
