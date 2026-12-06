// task: Evaluate fitness (float) for particles with a time-varying fitness landscape using current iteration.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles: float pointer to array of particle states, size N
//         fitness: float pointer to output array of fitness values, size N
//         time:    float representing the current iteration time
// bounds: N > 0, particles and fitness are properly aligned and allocated
// launch: grid-stride loop, block size is a multiple of 32

__device__ float computeFitness(float particleState) {
    // Example fitness function: simple quadratic
    return particleState * particleState;
}

extern "C" __global__ void kernel_entry(float* particles, float* fitness, float time) {
    const int N = blockDim.x * gridDim.x;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return; // Bounds check

    float particleState = particles[idx];
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
    fitness[idx] = computeFitness(particleState); // Evaluate fitness
}
