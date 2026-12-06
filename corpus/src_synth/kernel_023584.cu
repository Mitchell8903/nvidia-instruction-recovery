// task: Particle-in-Cell charge deposition to grid (atomic, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles: array of particle positions and charges
// bounds: particles is a valid pointer, num_particles > 0, grid_size > 0
// launch: num_blocks * blockDim.x >= num_particles

__device__ double clamp(double value) {
    if (value < 0.0) return 0.0;
    if (value > 1.0) return 1.0;
    return value;
}

extern "C" __global__ void kernel_entry(const double* particles, double* grid, int num_particles, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    const double* particle = &particles[idx * 3];
    double charge = particle[2];

    double x = particle[0] * (grid_size - 1);
    double y = particle[1] * (grid_size - 1);

    int ix = (int)x;
    int iy = (int)y;

    double wx = x - ix;
    double wy = y - iy;

    if (ix < 0 || ix >= grid_size) return;
    if (iy < 0 || iy >= grid_size) return;

    __shared__ double shared_grid[2][2];
    int sx = threadIdx.x % 2;
    int sy = threadIdx.y % 2;

    shared_grid[sy][sx] = charge * (1.0 - wx) * (1.0 - wy);
    if (threadIdx.x < blockDim.x / 2) __syncthreads(); // Divergent barrier

    atomicAdd(&grid[iy * grid_size + ix], shared_grid[sy][sx]);
}
