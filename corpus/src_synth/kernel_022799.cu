// task: Calculate new velocities (float) for particles using velocity damping.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   old_velocity: float pointer to the old velocities of particles
// bounds: N is the number of particles, must be positive
// launch: grid-stride loop with block size 256

__device__ void applyVelocityDamping(float& velocity, const float dampingFactor) {
    velocity *= dampingFactor;
}

extern "C" __global__ void kernel_entry(float* old_velocity, const float dampingFactor, const int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        applyVelocityDamping(old_velocity[idx], dampingFactor); // Removed __syncthreads()
    }
}
