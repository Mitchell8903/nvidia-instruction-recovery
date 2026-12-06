// task: Compute density for a boundary layer of particles (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: float* - array of particle positions
// bounds: 0 <= i < num_particles, 0 <= x,y,z < grid_size
// launch: 1D grid with number of blocks = (num_particles + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* particles, int num_particles, float grid_size, float* densities) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    long long x = (long long)particles[idx] / grid_size;
    if (x < 0 || x >= grid_size) return;

    // Calculate density within the boundary layer
    float local_density = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        int nx = x + dx;
        if (nx >= 0 && nx < grid_size) {
            local_density += 1.0f;
        }
    }

    densities[idx] = local_density;
}
