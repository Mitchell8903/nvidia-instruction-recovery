// task: Update ghost cells for a 3D finite difference grid (float, periodic boundaries)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_grid: pointer to 3D float array representing the finite difference grid
// bounds: d_grid is a 3D array with dimensions Nx x Ny x Nz
// launch: 1D block size (blockSize), 3D grid size (gridSize), where gridSize.x * gridSize.y * gridSize.z = totalGridPoints

__device__ void update_ghost_cells(float* d_grid, long long Nx, long long Ny, long long Nz, int blockSize) {
    // Calculate global index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Compute 3D indices
    long long x = idx % Nx;
    long long y = (idx / Nx) % Ny;
    long long z = idx / (Nx * Ny);

    // Update ghost cells with periodic boundary conditions
    if (x == 0) {
        d_grid[idx] = d_grid[(Nx - 1) + x + y * Nx + z * Nx * Ny];
    } else if (x == Nx - 1) {
        d_grid[idx] = d_grid[x + y * Nx + z * Nx * Ny];
    }

    if (y == 0) {
        d_grid[idx] = d_grid[x + (Ny - 1) * Ny + y * Nx + z * Nx * Ny];
    } else if (y == Ny - 1) {
        d_grid[idx] = d_grid[x + y * Nx + z * Nx * Ny];
    }

    if (z == 0) {
        d_grid[idx] = d_grid[x + y * Nx + (Nz - 1) * Nz * Nx + z * Nx * Ny];
    } else if (z == Nz - 1) {
        d_grid[idx] = d_grid[x + y * Nx + z * Nx * Ny];
    }
}

extern "C" __global__ void kernel_entry(float* d_grid, long long Nx, long long Ny, long long Nz) {
    update_ghost_cells(d_grid, Nx, Ny, Nz, blockDim.x);
}
