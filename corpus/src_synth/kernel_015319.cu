// task: Compute `float` cell-centered magnetic field magnitude on a grid.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   bx: block size x
// bounds: global memory is at least (bx+2)x(bx+2) cells in each dimension
// launch: 1D grid of ((gridDim.x-1)/bx + 1) blocks

__device__ float compute_magnitude(float Bx, float By, float Bz) {
    return sqrt(Bx * Bx + By * By + Bz * Bz);
}

extern "C" __global__ void kernel_entry(
    const float* Bx_grid, const float* By_grid, const float* Bz_grid,
    float* Bmag_grid) {

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= gridDim.x * blockDim.x - 1) return;

    Bmag_grid[x] = compute_magnitude(Bx_grid[x], By_grid[x + 1], Bz_grid[x]); // OOB READ
}
