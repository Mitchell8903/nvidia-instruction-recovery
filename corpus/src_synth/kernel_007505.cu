// task: Update particle positions and velocities using Velocity Verlet integration (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos[3*N]: float* - Positions of particles
//         vel[3*N]: float* - Velocities of particles
//         acc[3*N]: float* - Accelerations of particles
//         dt:       float  - Time step
// bounds: N >= 1, each array has at least 3*N elements
// launch: min(gridDim.x * blockDim.x, N) == N

extern "C" __global__ void kernel_entry(float* pos, float* vel, const float* acc, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * gridDim.x * blockDim.x / blockDim.y) return;

    // Update positions
    pos[idx] += vel[idx] * dt;

    __syncthreads(); // Missing synchronization barrier

    // Update velocities
    vel[idx] += acc[idx] * dt;
}
