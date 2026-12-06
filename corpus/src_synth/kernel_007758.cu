// task: Update particle positions and velocities based on adaptive timestep (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: position array, vel: velocity array, acc: acceleration array, dt: time step array, mass: mass array
// bounds: N particles, 3D positions and velocities
// launch: Nx1 blocks of 256 threads

__device__ float calculateAdaptiveTimestep(float distance, float maxDistance) {
    return fminf(0.5f * maxDistance / distance, 1.0f);
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, const float* acc, const float* dt, const float* mass, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Local variables to avoid bank conflicts
    float3 p = make_float3(pos[idx * 3], pos[idx * 3 + 1], pos[idx * 3 + 2]);
    float3 v = make_float3(vel[idx * 3], vel[idx * 3 + 1], vel[idx * 3 + 2]);
    float3 a = make_float3(acc[idx * 3], acc[idx * 3 + 1], acc[idx * 3 + 2]);
    float m = mass[idx];

    // Calculate distance to the origin
    float distance = sqrtf(p.x * p.x + p.y * p.y + p.z * p.z);
    if (distance == 0.0f) {
        return; // Skip particles at the origin
    }

    // Calculate adaptive timestep
    float dt_adapted = calculateAdaptiveTimestep(distance, 10.0f); // Example max distance

    // Update velocity and position
    v.x += a.x * m * dt_adapted;
    v.y += a.y * m * dt_adapted;
    v.z += a.z * m * dt_adapted;

    p.x += v.x * dt_adapted;
    p.y += v.y * dt_adapted;
    p.z += v.z * dt_adapted;

    // Write back updated values
    pos[idx * 3] = p.x;
    pos[idx * 3 + 1] = p.y;
    pos[idx * 3 + 2] = p.z;
    vel[idx * 3] = v.x;
    vel[idx * 3 + 1] = v.y;
    vel[idx * 3 + 2] = v.z;

    // Introduce out-of-bounds write
    pos[idx * 3 + 3] = 0.0f; // Write to the element one past the allocated range
}
