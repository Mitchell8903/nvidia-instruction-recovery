// task: Integrate `float` particle positions using a mixed-precision Velocity Verlet
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dt: time step (double), mass_inv: inverse masses (const float*), pos: positions (float*), vel: velocities (float*), acc: accelerations (float*)
// bounds: grid size is 1D with N particles, blockDim.x is the number of threads per block
// launch: one thread per particle

extern "C" __global__ void kernel_entry(double dt, const float* mass_inv, float* pos, float* vel, float* acc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= gridDim.x * blockDim.x) return;

    // Shared memory for positions and velocities
    __shared__ float s_pos[256];
    __shared__ float s_vel[256];

    // Load data into shared memory
    s_pos[threadIdx.x] = pos[idx];
    s_vel[threadIdx.x] = vel[idx];
    
    // Update velocities and positions (Velocity Verlet)
    float new_vel = s_vel[threadIdx.x] + 0.5f * dt * acc[idx];
    float new_pos = s_pos[threadIdx.x] + dt * new_vel;

    // Swap the order of write back to global memory
    pos[idx] = new_pos;  // Remove this line
    __syncthreads();     // Add a barrier here
    vel[idx] = new_vel;
}
