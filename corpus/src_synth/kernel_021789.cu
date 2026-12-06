// task: Update particle velocity for half precision PSO.
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define MAX_PARTICLES 1024

__device__ float clamp(float value, float min, float max) {
    return fmaxf(fminf(value, max), min);
}

extern "C" __global__ void kernel_entry(float* positions, float* velocities, float* personalBests, float* globalBest, float* cognitiveWeight, float* socialWeight, float inertia, int numParticles, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    for (int d = 0; d < dim; ++d) {
        // Calculate personal best error
        float personalBestError = positions[idx*dim + d] - personalBests[idx*dim + d];
        // Calculate global best error
        float globalBestError = positions[idx*dim + d] - *globalBest;

        // Update velocity
        velocities[idx*dim + d] = inertia * velocities[idx*dim + d] +
                                  cognitiveWeight[idx] * personalBestError +
                                  socialWeight[idx] * globalBestError;

        // Remove or comment out __syncthreads() to introduce race condition
        // __syncthreads();

        // Clamp velocity
        velocities[idx*dim + d] = clamp(velocities[idx*dim + d], -1.0f, 1.0f);
    }
}
