// task: Update positions and velocities using a constrained molecular dynamics integrator (float, RATTLE algorithm)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos:        [pointer to input particle positions]
//         vel:        [pointer to input particle velocities]
//         f:          [pointer to input forces]
//         mass:       [pointer to input masses]
//         dt:         [time step size, float]
//         lambda:     [RATTLE constraint parameter, float]
// bounds: pos, vel, f, mass are aligned on 32-byte boundaries
// launch: grid stride loop over particles, block size multiple of warp size

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* f, const float* mass, float dt, float lambda) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    extern __shared__ float s_pos[];
    extern __shared__ float s_vel[];
    extern __shared__ float s_f[];

    // Load data to shared memory
    s_pos[threadIdx.x] = pos[idx];
    s_vel[threadIdx.x] = vel[idx];
    s_f[threadIdx.x] = f[idx];

    float x_new = s_pos[threadIdx.x] + s_vel[threadIdx.x] * dt;
    float v_new = s_vel[threadIdx.x] + (s_f[threadIdx.x] / mass[idx]) * dt;

    // RATTLE constraint
    s_pos[threadIdx.x] = x_new - lambda * (x_new - s_pos[threadIdx.x]);
    s_vel[threadIdx.x] = v_new - lambda * (v_new - s_vel[threadIdx.x]);

    pos[idx] = s_pos[threadIdx.x];
    vel[idx] = s_vel[threadIdx.x];
}
