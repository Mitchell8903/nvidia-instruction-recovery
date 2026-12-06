// task: Integrate particle properties using a Predictor-Corrector scheme (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* particles - array of particle positions and velocities
// bounds: each particle has 2 components (position and velocity)
// launch: grid stride loop over all particles

__device__ void predictor(float* particles, int idx, float dt) {
    particles[idx * 2 + 0] += particles[idx * 2 + 1] * dt; // WAW race here
}

__device__ void corrector(float* particles, int idx, float dt) {
    particles[idx * 2 + 1] *= 0.5f; // simple correction for demonstration
}

extern "C" __global__ void kernel_entry(float* particles, int nparticles, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < nparticles) {
        predictor(particles, idx, dt);
        __syncthreads();
        corrector(particles, idx, dt);
    }
}
