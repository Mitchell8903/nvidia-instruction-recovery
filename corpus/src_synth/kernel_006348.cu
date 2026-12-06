// task: Perform a particle-plane collision response for frictional contact (float, tangential impulse calculation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: Pointer to particle positions and velocities
// bounds: particles is a 2D array with dimensions [num_particles][4] where each row is [x, y, z, v]
// launch: num_particles must be divisible by blockDim.x

__device__ float calculateFrictionalImpulse(float normalVelocity, float frictionCoefficient) {
    return -normalVelocity * frictionCoefficient;
}

extern "C" __global__ void kernel_entry(float* particles, int num_particles, float frictionCoefficient) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_particles) {
        return;
    }

    // Assuming particle positions and velocities are stored as [x, y, z, v]
    float normalVelocity = particles[idx * 4 + 3]; // Extract velocity
    float impulse = calculateFrictionalImpulse(normalVelocity, frictionCoefficient);
    particles[idx * 4 + 3] += impulse; // Apply impulse

    __syncthreads(); // Ensure all threads have updated their impulses before proceeding
}
