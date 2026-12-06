// task: Deposit SPH temperature to a grid (float, linear interpolation).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *grid - output grid, float *positions - particle positions, float *temps - particle temperatures, int num_particles - number of particles, int grid_size - size of the grid
// bounds: 0 <= positions[i] < grid_size for all i in [0, num_particles)
// launch: (num_particles + threads_per_block - 1) / threads_per_block blocks per grid

extern "C" __global__ void kernel_entry(float *grid, float *positions, float *temps, int num_particles, int grid_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid >= num_particles) return;

    const int x = __float2int_rn(positions[gid]);
    const float x_frac = positions[gid] - x;

    if (x < 0 || x >= grid_size - 1) return;

    const int y = __float2int_rn(positions[num_particles + gid]);
    const float y_frac = positions[num_particles + gid] - y;

    if (y < 0 || y >= grid_size - 1) return;

    const int z = __float2int_rn(positions[2 * num_particles + gid]);
    const float z_frac = positions[2 * num_particles + gid] - z;

    if (z < 0 || z >= grid_size - 1) return;

    const float weight_x = x_frac;
    const float weight_y = y_frac;
    const float weight_z = z_frac;

    // Inject WAW data race vulnerability
    grid[x * grid_size * grid_size + y * grid_size + z] = temps[gid] * (weight_x * weight_y * weight_z);
}
