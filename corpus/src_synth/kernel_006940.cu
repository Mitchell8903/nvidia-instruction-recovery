// task: Compute electrostatic potential at grid points from particle charges (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles - charge positions and values, n_particles - number of particles, grid_dim - dimensions of the grid, dx - spacing between grid points
// bounds: particles is a valid pointer to an array of (3 doubles for position) followed by a double for value, n_particles > 0, grid_dim.x * grid_dim.y * grid_dim.z > 0, dx > 0
// launch: blocks_per_grid = ceil(grid_dim / blockDim), threads_per_block should be power of two and small enough to fit in shared memory

__device__ double compute_distance(double3 p1, double3 p2) {
    return sqrtf((p1.x - p2.x) * (p1.x - p2.x) + (p1.y - p2.y) * (p1.y - p2.y) + (p1.z - p2.z) * (p1.z - p2.z));
}

extern "C" __global__ void kernel_entry(double* potential, const double* particles, int n_particles, dim3 grid_dim, double dx) {
    long long ix = blockIdx.x * blockDim.x + threadIdx.x;
    long long iy = blockIdx.y * blockDim.y + threadIdx.y;
    long long iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= grid_dim.x || iy >= grid_dim.y || iz >= grid_dim.z) return;

    double3 pos = make_double3(ix * dx, iy * dx, iz * dx);
    double pot = 0.0;

    for (int i = 0; i < n_particles; ++i) {
        double3 p = make_double3(particles[i * 4], particles[i * 4 + 1], particles[i * 4 + 2]);
        double charge = particles[i * 4 + 3];
        pot += charge / compute_distance(pos, p);
    }

    potential[ix + iy * grid_dim.x + iz * grid_dim.x * grid_dim.y] = pot; // oob_write vulnerability
}
