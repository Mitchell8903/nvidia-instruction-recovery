// task: Find neighbors for `double` precision particles using a uniform grid (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_particles - double* of particle positions
//         h_grid_size - int, size of the grid
//         d_neighbors - int**, output array for neighbor indices
// bounds: h_grid_size > 0, particles are within grid bounds
// launch: gridDim.x * blockDim.x >= number_of_particles
extern "C" __global__ void kernel_entry(double* d_particles, int h_grid_size, int** d_neighbors) {
    long long particle_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_index >= h_grid_size * h_grid_size) return;

    double particle_x = d_particles[particle_index];
    double particle_y = d_particles[h_grid_size * h_grid_size + particle_index];

    int grid_x = static_cast<int>(particle_x / h_grid_size);
    int grid_y = static_cast<int>(particle_y / h_grid_size);

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (grid_x + dx >= 0 && grid_x + dx < h_grid_size &&
                grid_y + dy >= 0 && grid_y + dy < h_grid_size) {
                int neighbor_index = (grid_x + dx) * h_grid_size + (grid_y + dy);
                if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
                d_neighbors[neighbor_index][threadIdx.x] = particle_index;
            }
        }
    }
}
