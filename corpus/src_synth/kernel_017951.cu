// task: Update global state using a particle filter (weights update, double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   weights: pointer to float array of particle weights
// bounds: weights is a valid array of size nParticles
// launch: 1 block with nParticles threads

__device__ __forceinline__ float clamp(float value, float min, float max) {
    return fmaxf(fminf(value, max), min);
}

extern "C" __global__ void kernel_entry(float* weights, const float* observations, int nParticles, float observationNoise) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    // Perform weight update based on observation noise
    float predictedWeight = 1.0f / sqrtf(2 * M_PI * observationNoise);
    weights[idx] = predictedWeight * expf(-0.5f * powf((weights[idx] - observations[idx]), 2) / observationNoise);

    // Clamp weight to be non-negative
    weights[idx] = clamp(weights[idx], 0.0f, 1e38f); // Avoid very large values

    __syncthreads(); // Ensure all writes are visible before reading back
}
