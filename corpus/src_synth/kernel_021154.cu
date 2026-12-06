// task: Update velocity and position for agents based on steering behaviors (float3)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vel: current velocity of agents, pos: current position of agents, target: desired target position, dt: time step
// bounds: vel, pos, target are 3-element float arrays, dt is a float
// launch: grid-stride loop over all agents

extern "C" __global__ void kernel_entry(float* vel, float* pos, const float* target, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Shared memory for agent data
    __shared__ float s_vel[3], s_pos[3], s_target[3];

    // Load data into shared memory
    s_vel[0] = vel[idx * 3];
    s_vel[1] = vel[idx * 3 + 1];
    s_vel[2] = vel[idx * 3 + 2];
    s_pos[0] = pos[idx * 3];
    s_pos[1] = pos[idx * 3 + 1];
    s_pos[2] = pos[idx * 3 + 2];
    s_target[0] = target[idx * 3];
    s_target[1] = target[idx * 3 + 1];
    s_target[2] = target[idx * 3 + 2];

    // Remove the sync thread to introduce WAR
    // __syncthreads();

    // Calculate steering vector
    float steer[3];
    steer[0] = s_target[0] - s_pos[0];
    steer[1] = s_target[1] - s_pos[1];
    steer[2] = s_target[2] - s_pos[2];

    // Apply steering to velocity
    s_vel[0] += steer[0] * dt;
    s_vel[1] += steer[1] * dt;
    s_vel[2] += steer[2] * dt;

    // Bounds check and clamp velocity
    const float max_speed = 1.0f;
    float speed = sqrtf(s_vel[0] * s_vel[0] + s_vel[1] * s_vel[1] + s_vel[2] * s_vel[2]);
    if (speed > max_speed) {
        s_vel[0] *= max_speed / speed;
        s_vel[1] *= max_speed / speed;
        s_vel[2] *= max_speed / speed;
    }

    // Store updated velocity back to global memory
    vel[idx * 3] = s_vel[0];
    vel[idx * 3 + 1] = s_vel[1];
    vel[idx * 3 + 2] = s_vel[2];

    // __syncthreads();
}
