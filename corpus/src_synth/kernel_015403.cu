// task: Deposit `float` heat flux onto a grid from PIC particles using `atomicAdd`.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   f_heat_flux: float array to deposit heat flux
// bounds: grid_size is the size of the grid, num_particles is the number of PIC particles, particle_x and particle_y are arrays of int representing the particle positions
// launch: 1D grid with blockDim.x threads

extern "C" __global__ void kernel_entry(float* f_heat_flux, const int* particle_x, const int* particle_y, const float* heat_flux_per_particle, int grid_size, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_particles) return;

    int x = particle_x[idx];
    int y = particle_y[idx];

    // bounds check
    if (x < 0 || x >= grid_size || y < 0 || y >= grid_size) return;

    f_heat_flux[y * grid_size + x] += heat_flux_per_particle[idx];  // Removed atomicAdd and moved write before read
}
