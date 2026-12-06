// task: Simulate a simple 2D pendulum system using explicit Euler (float, update angle and angular velocity)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dt - time step size (float)
// bounds: grid.x = number of pendulums, block.x = 1
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(float *angles, float *velocities, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x) return;

    float angle = angles[idx];
    float velocity = velocities[idx];

    // Explicit Euler update
    float next_angle = angle + velocity * dt;
    float next_velocity = velocity; // Assuming no external torque

    // Bounds check and wrap-around for angle
    if (next_angle > M_PI) {
        next_angle -= 2.0f * M_PI;
    } else if (next_angle < -M_PI) {
        next_angle += 2.0f * M_PI;
    }

    angles[idx] = next_angle;
    velocities[idx] = next_velocity;

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
