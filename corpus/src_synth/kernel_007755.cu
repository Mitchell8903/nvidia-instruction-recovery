// task: Update particle velocities from predicted accelerations (float, PCISPH)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   velocities: float* - output velocities
//         accelerations: float* - input accelerations
//         dt: float - time step
// bounds: velocities and accelerations have equal length
// launch: grid stride, linearly mapped particles

__device__ __forceinline__ void updateVelocity(float& velocity, const float acceleration, const float dt) {
    velocity += acceleration * dt;
}

extern "C" __global__ void kernel_entry(float* velocities, const float* accelerations, const float dt, int numParticles) {
    long long particleIndex = blockIdx.x * blockDim.x + threadIdx.x;

    if (particleIndex >= numParticles) {
        return;
    }

    float& velocity = velocities[particleIndex];
    const float acceleration = accelerations[particleIndex];

    updateVelocity(velocity, acceleration, dt);

    __syncthreads();  // Divergent barrier: only some threads reach here
}
