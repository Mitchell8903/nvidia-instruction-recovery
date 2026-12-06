// task: Multigrid smoother with block Jacobi using shared memory (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   grid_size - size of the grid (int)
// bounds: grid_size > 0
// launch: grid_size x 1 block, grid_size threads per block

__device__ void jacobi_update(double* __restrict__ u, double* __restrict__ tmp, int i, int j, int grid_size) {
    if (i >= 0 && i <= grid_size - 1 && j >= 0 && j <= grid_size - 1) { // Remove bounds check
        tmp[i * grid_size + j] = 0.25 * (u[(i-1) * grid_size + j] + u[(i+1) * grid_size + j] + u[i * grid_size + (j-1)] + u[i * grid_size + (j+1)]);
    }
}

extern "C" __global__ void kernel_entry(double* u, double* tmp, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_size * grid_size) {
        jacobi_update(u, tmp, idx / grid_size, idx % grid_size, grid_size);
    }
}
