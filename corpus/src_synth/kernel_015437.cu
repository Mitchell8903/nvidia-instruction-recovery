// task: Apply `float` adaptive time-step to each particle based on local forces.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos - [3 * n] positions of particles (x, y, z)
//        vel - [3 * n] velocities of particles (vx, vy, vz)
//        forces - [3 * n] net forces acting on each particle (fx, fy, fz)
//        dt - time step
// bounds: pos, vel, forces are properly allocated and initialized
// launch: grid stride loop, block size must be 1 thread per particle

__device__ float compute_force_magnitude(float fx, float fy, float fz) {
    return sqrtf(fx * fx + fy * fy + fz * fz);
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, const float* forces, float dt, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float fx = forces[idx];
    float fy = forces[idx + n]; // OOB READ: shifted by +1
    float fz = forces[idx + 2 * n];

    float force_magnitude = compute_force_magnitude(fx, fy, fz);
    float new_dt = dt / force_magnitude;

    vel[idx] += fx * new_dt;
    vel[idx + n] += fy * new_dt;
    vel[idx + 2 * n] += fz * new_dt;

    pos[idx] += vel[idx] * new_dt;
    pos[idx + n] += vel[idx + n] * new_dt;
    pos[idx + 2 * n] += vel[idx + 2 * n] * new_dt;
}
