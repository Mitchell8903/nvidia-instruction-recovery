// task: Deposit `float` particle pressure onto a grid with quadratic shape function.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ pressure_grid, float* __restrict__ particles,
                                         int grid_size_x, int grid_size_y, int particle_count) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx >= particle_count) return;

    const float particle_pressure = particles[global_idx];
    const float x = particles[global_idx + particle_count];  // Shifted by +1
    const float y = particles[global_idx + 2 * particle_count];

    const int i = static_cast<int>(x);
    const int j = static_cast<int>(y);

    if (i < 0 || i >= grid_size_x - 1 || j < 0 || j >= grid_size_y - 1) return;

    const float dx = x - i;
    const float dy = y - j;

    const float w00 = (1 - dx) * (1 - dy);
    const float w01 = (1 - dx) * dy;
    const float w10 = dx * (1 - dy);
    const float w11 = dx * dy;

    pressure_grid[(j + 1) * grid_size_x + i] += particle_pressure * w10;
    pressure_grid[(j + 1) * grid_size_x + i + 1] += particle_pressure * w11;  // Out-of-bounds read
    pressure_grid[j * grid_size_x + i] += particle_pressure * w00;
    pressure_grid[j * grid_size_x + i + 1] += particle_pressure * w01;

    __syncthreads();
}
