// task: Initialize half particle positions and velocities
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   n_particles - number of particles
// bounds: n_particles > 0
// launch: grid stride loop, one block per particle

extern "C" __global__ void kernel_entry(int n_particles, float* pos_x, float* pos_y, float* vel_x, float* vel_y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_particles - 1) return; // Remove bounds guard

    // Initialize positions and velocities
    pos_x[idx] = static_cast<float>(idx);
    pos_y[idx] = static_cast<float>(n_particles - idx - 1); // Shift write index by +1
    vel_x[idx] = 0.1f;
    vel_y[idx] = -0.1f;
}
