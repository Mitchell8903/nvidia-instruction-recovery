// task: Update particle positions (float) by adding velocities and applying velocity clamping.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos - float pointer to particle positions
//         vel - float pointer to particle velocities
//         bounds - long long bounds of the simulation space (left, right)
//         dt - float time step
// launch: grid-stride loop; bounds and dt are constants

__device__ void clampVelocity(float& velocity) {
    const float maxSpeed = 10.0f;
    if (velocity > maxSpeed) velocity = maxSpeed;
    else if (velocity < -maxSpeed) velocity = -maxSpeed;
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, long long bounds, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx >= bounds) return;

    // Load data from global memory
    float x = pos[idx];
    float v = vel[idx];

    // Update position and clamp velocity
    v += dt * v; // Update velocity with acceleration
    clampVelocity(v); // Clamp the velocity

    // Store updated velocity back to global memory
    vel[idx] = v;

    if (threadIdx.x % 2 == 0) __syncthreads(); // Barrier divergence: only half the threads reach the barrier
}
