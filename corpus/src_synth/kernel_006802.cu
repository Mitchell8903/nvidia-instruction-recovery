// task: Interpolate grid electrostatic potential to particle positions (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pot: electrostatic potential array [grid_size * grid_size]
// bounds: pot is a 2D array, size = [grid_size * grid_size]
// launch: any launch configuration

__device__ float interpolate_potential(float* pot, int grid_size, int x, int y) {
    // Clamp coordinates to be within the grid boundaries
    int clamp_x = max(0, min(grid_size - 1, x));
    int clamp_y = max(0, min(grid_size - 1, y));

    // Interpolate potential values around the particle position
    float dx = x - clamp_x;
    float dy = y - clamp_y;

    float pot_top_left = pot[clamp_x * grid_size + clamp_y];
    float pot_top_right = pot[(clamp_x + 1) * grid_size + clamp_y];
    float pot_bottom_left = pot[clamp_x * grid_size + (clamp_y + 1)];
    float pot_bottom_right = pot[(clamp_x + 1) * grid_size + (clamp_y + 1)];

    float interpolated_pot = pot_top_left * (1.0f - dx) * (1.0f - dy)
                          + pot_top_right * dx * (1.0f - dy)
                          + pot_bottom_left * (1.0f - dx) * dy
                          + pot_bottom_right * dx * dy;

    return interpolated_pot;
}

extern "C" __global__ void kernel_entry(float* pot, float* particle_positions, float* interpolated_potential, int grid_size, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_particles) {
        // Extract x and y coordinates of the particle
        float x = particle_positions[idx * 2];
        float y = particle_positions[idx * 2 + 1];

        // Interpolate potential for the particle position
        float interpolated_pot = interpolate_potential(pot, grid_size, static_cast<int>(x), static_cast<int>(y));

        // Store the interpolated potential (WAW data race introduced here)
        interpolated_potential[idx] = interpolated_pot;  // Removed atomic operation and serialisation check
    }
}
