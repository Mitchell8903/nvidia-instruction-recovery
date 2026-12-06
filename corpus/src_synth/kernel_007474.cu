// task: Update particle positions using Euler integration (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dt - time step (float), pos - particle positions (float*), vel - particle velocities (float*)
// bounds: grid size must be large enough to accommodate all particles
// launch: grid_size * block_size >= number_of_particles

extern "C" __global__ void kernel_entry(float dt, float* pos, float* vel) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // bounds check
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    // update position using Euler integration
    pos[idx] = dt * vel[idx]; // Removed atomicAdd and replaced with plain non-atomic write
}
