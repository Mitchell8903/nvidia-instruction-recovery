// task: Calculate exact exchange contribution to Fock matrix using numerical integration (real-space hybrid DFT), double.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   density (input, double pointer), grid_size (input, int)
// bounds: density is a 3D array of size grid_size x grid_size x grid_size
// launch: 1D block, 1D grid, linear index for density elements

__device__ double calculate_exchange_contribution(double *density, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size * grid_size * grid_size) return 0.0;

    // Bounds check
    int x = idx % grid_size;
    int y = (idx / grid_size) % grid_size;
    int z = idx / (grid_size * grid_size);

    double contribution = 0.0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;

                int nx = (x + dx + grid_size) % grid_size;
                int ny = (y + dy + grid_size) % grid_size;
                int nz = (z + dz + grid_size) % grid_size;

                // Out-of-bounds read
                contribution += density[nx * grid_size * grid_size + ny * grid_size + nz];
            }
        }
    }

    return contribution;
}

extern "C" __global__ void kernel_entry(double *density, int grid_size, double *result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size * grid_size * grid_size) return;

    // Calculate exchange contribution
    double contribution = calculate_exchange_contribution(density, grid_size);

    // Store the result in global memory
    atomicAdd(result, contribution);
}
