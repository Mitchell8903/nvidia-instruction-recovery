// task: Particle velocity update (float, velocity Verlet, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos - float* position array [nParticles]
//         vel - float* velocity array [nParticles]
//         acc - float* acceleration array [nParticles]
//         dt  - float  time step
// bounds: nParticles > 0, pos/vel/acc arrays aligned to cache line size
// launch: blockDim.x = warpSize (32), gridDim.x * blockDim.x >= nParticles

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* acc, float dt) {
    const int nParticles = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= nParticles) return;

    // Load position and velocity
    __shared__ float s_pos[32];
    __shared__ float s_vel[32];

    s_pos[threadIdx.x] = pos[idx * 3];
    s_vel[threadIdx.x] = vel[idx * 3];
    __syncthreads();

    // Update velocity (Verlet method)
    s_vel[threadIdx.x] += acc[idx * 3] * dt;

    // Update position
    s_pos[threadIdx.x] += s_vel[threadIdx.x] * dt;
    pos[idx * 3] = s_pos[threadIdx.x]; // WAW race here

    __syncthreads();

    // Store updated velocity
    vel[idx * 3] = s_vel[threadIdx.x];
}
