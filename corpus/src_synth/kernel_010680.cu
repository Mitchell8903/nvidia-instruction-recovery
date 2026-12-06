// task: MC path generation for GBM, storing path in shared memory and then reducing to global (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculateDrift(float S, float mu, float dt) {
    return mu * S * dt;
}

__device__ float calculateDiffusion(float S, float sigma, float sqrt_dt) {
    return sigma * S * sqrt_dt;
}

extern "C" __global__ void kernel_entry(int seed, int steps, float dt, float mu, float sigma, float* paths) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long pathIdx = idx * (steps + 1);
    const float sqrt_dt = sqrt(dt);

    __shared__ float sharedPaths[256];
    
    if (threadIdx.x < 256) {
        sharedPaths[threadIdx.x] = 0.0f; // Initialize shared memory
    }
    __syncthreads();

    long long globalIdx = pathIdx;
    float S = 1.0f; // Initial stock price

    for (int t = 1; t <= steps; ++t) {
        float drift = calculateDrift(S, mu, dt);
        float diffusion = calculateDiffusion(S, sigma, sqrt_dt);

        __shared__ float sharedDrift[256];
        __shared__ float sharedDiffusion[256];

        if (threadIdx.x < 256) {
            sharedDrift[threadIdx.x] = drift;
            sharedDiffusion[threadIdx.x] = diffusion;
        }
        __syncthreads();

        S += sharedDrift[threadIdx.x] + sharedDiffusion[threadIdx.x] * __sinf(idx); // Simulating random walk

        if (threadIdx.x < 256) {
            paths[pathIdx + t] = S; // Store path in global memory directly
        }
        __syncthreads();

        globalIdx += blockDim.x;
    }

    paths[pathIdx + steps] = S; // Store final price in global memory
}
