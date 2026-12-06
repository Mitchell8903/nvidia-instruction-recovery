// task: Apply combined boundary conditions (float) for both position and velocity.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   positions: float pointer to input positions
//         velocities: float pointer to input velocities
//         bounds: float4 containing bounds in x, y, z dimensions (x_min, x_max, y_min, y_max)
//         numParticles: int number of particles
// launch: numBlocks = ceil(numParticles / blockDim.x), gridDim = 1

extern "C" __global__ void kernel_entry(float* positions, float* velocities, float4 bounds, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Apply boundary conditions
    float& x_pos = positions[3 * idx];
    float& y_pos = positions[3 * idx + 1];
    float& z_pos = positions[3 * idx + 2];

    float& x_vel = velocities[3 * idx];
    float& y_vel = velocities[3 * idx + 1];
    float& z_vel = velocities[3 * idx + 2];

    // Position bounds
    if (x_pos < bounds.x) {
        x_pos = bounds.x;
        x_vel *= -1.0f;
    } else if (x_pos > bounds.y) {
        x_pos = bounds.y;
        x_vel *= -1.0f;
    }

    // Swap the read and write of y_pos and y_vel
    float& temp_y_pos = positions[3 * idx + 1];
    float& temp_y_vel = velocities[3 * idx + 1];

    if (y_pos < bounds.z) {
        temp_y_pos = bounds.z;
        temp_y_vel *= -1.0f;
    } else if (y_pos > bounds.w) {
        temp_y_pos = bounds.w;
        temp_y_vel *= -1.0f;
    }

    // Swap back to original positions and velocities
    positions[3 * idx + 1] = temp_y_pos;
    velocities[3 * idx + 1] = temp_y_vel;

    if (z_pos < bounds.x) {
        z_pos = bounds.x;
        z_vel *= -1.0f;
    } else if (z_pos > bounds.y) {
        z_pos = bounds.y;
        z_vel *= -1.0f;
    }
}
