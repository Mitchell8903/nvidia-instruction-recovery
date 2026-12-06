// task: Apply external force to SPH particles (float, wind force based on particle velocity)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles - array of SPH particles (x, y, z, vx, vy, vz)
// bounds: particles is at least length grid_size * block_size
// launch: 1D launch with blockDim.x = block_size, gridDim.x = grid_size

__device__ float compute_wind_force(float particle_vx, float particle_vy) {
    const float wind_speed = 10.0f; // example wind speed
    const float wind_direction_x = -0.5f; // example wind direction
    const float wind_direction_y = 0.866f; // example wind direction
    return (particle_vx * wind_direction_x + particle_vy * wind_direction_y) * wind_speed;
}

extern "C" __global__ void kernel_entry(float* particles, int grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    // read particle data
    float x = particles[idx * 3];
    float y = particles[idx * 3 + 1];
    float z = particles[idx * 3 + 2];
    float vx = particles[idx * 6 + 3];
    float vy = particles[idx * 6 + 4];
    float vz = particles[idx * 6 + 5];

    // compute wind force
    float fx = compute_wind_force(vx, vy);
    float fy = 0.0f; // no y-component in the given example
    float fz = 0.0f; // no z-component in the given example

    // write updated particle data
    particles[idx * 6 + 4] += fy; // out-of-bounds write here
}
