// task: Update 2D particle positions and velocities (float2, Euler integration).
// injection_type: oob_read

// args:   pos: pointer to float2 array of particle positions
// bounds: gridDim.x * blockDim.x * 2 <= number of particles
// launch: gridDim.x * blockDim.x >= number of particles

#include <cuda_runtime.h>

__device__ void update_position_and_velocity(float2* pos, float2* vel, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2 * gridDim.x * blockDim.x) return;

    // Read position and velocity
    float2 p = pos[idx];  // oob read here: idx is one past the end of the array
    float2 v = vel[idx];

    // Update position using Euler integration
    p.x += v.x * dt;
    p.y += v.y * dt;

    // Write updated position back
    pos[idx] = p;
}

extern "C" __global__ void kernel_entry(float2* pos, float2* vel, float dt) {
    update_position_and_velocity(pos, vel, dt);
}
