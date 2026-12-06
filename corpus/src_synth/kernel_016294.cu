// task: Update agent position using Runge-Kutta 4th order (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* velocities, float dt) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Shared memory for intermediate results
    extern __shared__ float s_data[];
    float k1[2], k2[2], k3[2], k4[2];
    float pos[2], vel[2];

    // Load initial data into shared memory
    pos[0] = positions[idx * 2];
    pos[1] = positions[idx * 2 + 1];
    vel[0] = velocities[idx * 2];
    vel[1] = velocities[idx * 2 + 1];

    __syncthreads();

    // Calculate k1
    k1[0] = vel[0] * dt;
    k1[1] = vel[1] * dt;

    // Update position and velocity for k2 calculation
    pos[0] += k1[0] / 2.0f;
    pos[1] += k1[1] / 2.0f;
    __syncthreads();

    // Calculate k2
    k2[0] = velocities[idx * 2 + 0] * dt;
    k2[1] = velocities[idx * 2 + 1] * dt;

    // Update position and velocity for k3 calculation
    pos[0] += k2[0] / 2.0f;
    pos[1] += k2[1] / 2.0f;
    __syncthreads();

    // Calculate k3
    k3[0] = velocities[idx * 2 + 0] * dt;
    k3[1] = velocities[idx * 2 + 1] * dt;

    // Update position and velocity for k4 calculation
    pos[0] += k3[0];
    pos[1] += k3[1];
    __syncthreads();

    // Calculate k4
    k4[0] = velocities[idx * 2 + 0] * dt;
    k4[1] = velocities[idx * 2 + 1] * dt;

    // Update final position using RK4 formula
    positions[idx * 2] += (k1[0] + 2.0f * k2[0] + 2.0f * k3[0] + k4[0]) / 6.0f;
    positions[idx * 2 + 1] = (k1[1] + 2.0f * k2[1] + 2.0f * k3[1] + k4[1]) / 6.0f; // WAW data race here
}
