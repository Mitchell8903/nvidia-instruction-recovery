// task: Update particle velocities using 2nd order Runge-Kutta (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dt - time step, float
// bounds: grid.x is the number of particles, each thread handles one particle
// launch: grid.y must be 1, block.size must be 1

__device__ void update_velocity(float* vel, const float* acc, float dt) {
    int idx = threadIdx.x;
    __shared__ float s_vel[256];
    if (idx < blockDim.x) {
        s_vel[idx] = vel[idx];
        // Removed __syncthreads()
        vel[idx] += dt * 0.5f * (acc[idx] + acc[idx]);
    }
}

extern "C" __global__ void kernel_entry(float* vel, const float* acc, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;
    update_velocity(vel, acc, dt);
}
