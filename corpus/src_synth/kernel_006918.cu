// task: Interpolate PME forces from grid to particles using linear interpolation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *grid, int grid_width, float *positions, float *forces, int num_particles
// bounds: grid is a 2D array with dimensions [grid_width][3], positions are in [0, grid_width)
// launch: block size of (16, 16), minimum grid size of (1, ceil(num_particles / 256))

extern "C" __global__ void kernel_entry(float *grid, int grid_width, float *positions, float *forces, int num_particles) {
    const int particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= num_particles) return;

    float x = positions[particle_id * 3];
    float y = positions[particle_id * 3 + 1];
    float z = positions[particle_id * 3 + 2];

    int ix = static_cast<int>(x);
    int iy = static_cast<int>(y);
    int iz = static_cast<int>(z);

    if (ix < 0 || ix >= grid_width - 1 || iy < 0 || iy >= grid_width - 1 || iz < 0 || iz >= grid_width - 1) {
        return; // Out of bounds
    }

    float wx = x - ix;
    float wy = y - iy;
    float wz = z - iz;

    __shared__ float shared_grid[4][4][3];

    int tx = threadIdx.x % 2;
    int ty = threadIdx.y % 2;

    if (tx == 0) {
        shared_grid[ix + blockIdx.x * blockDim.x / 2][iy + blockIdx.y * blockDim.y / 2][tx] = grid[(ix + blockIdx.x * blockDim.x / 2) * grid_width * 3 + (iy + blockIdx.y * blockDim.y / 2) * 3];
    }
    if (ty == 0) {
        shared_grid[ix + blockIdx.x * blockDim.x / 2][iy + blockIdx.y * blockDim.y / 2][tx] = grid[(ix + blockIdx.x * blockDim.x / 2) * grid_width * 3 + (iy + blockIdx.y * blockDim.y / 2) * 3];
    }

    if (threadIdx.x < 8) { // Introduce divergence
        __syncthreads();
    }

    float fx = (1.0f - wx) * shared_grid[ix][iy][tx] + wx * shared_grid[ix + 1][iy][tx];
    float fy = (1.0f - wy) * shared_grid[ix][iy][ty] + wy * shared_grid[ix][iy + 1][ty];
    float fz = (1.0f - wz) * shared_grid[ix][iz][tx] + wz * shared_grid[ix][iz + 1][tx];

    forces[particle_id * 3] = fx;
    forces[particle_id * 3 + 1] = fy;
    forces[particle_id * 3 + 2] = fz;
}
