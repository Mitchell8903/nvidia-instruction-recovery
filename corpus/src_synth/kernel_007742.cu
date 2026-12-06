// task: Calculate and apply a global damping force to all particles (float3)
// injection_type: waw_data_race

#include <cuda_runtime.h>

struct Particle {
    float3 position;
    float3 velocity;
};

extern "C" __global__ void kernel_entry(Particle* particles, const float3 dampFactor, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numParticles) {
        return;
    }

    // Bounds check
    __syncthreads();

    float3& velocity = particles[idx].velocity;
    // WAW race introduced here: multiple threads write to the same memory address without atomicity
    velocity.x *= dampFactor.x;
    velocity.y *= dampFactor.y;
    velocity.z *= dampFactor.z;

    __syncthreads();
}
