// task: Multigrid V-cycle smoother (Red-Black Gauss-Seidel, double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input data array, out_data: output data array, grid_size: size of the grid, block_size: size of the block
// bounds: grid_size is even, block_size is odd
// launch: 1D grid, grid_size / block_size blocks, each thread computes one element

extern "C" __global__ void kernel_entry(double* in_data, double* out_data, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    // WAW data race vulnerability: remove the conditional check
    out_data[idx] = 0.0; // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS

    double value = 0.0;
    if (idx % 2 == 0) { // Red
        if (idx > 0) value += in_data[idx - 1];
        if (idx < grid_size - 1) value += in_data[idx + 1];
        value *= 0.5;
    } else { // Black
        if (idx > 0) value += in_data[idx - 1] * 2.0;
        if (idx < grid_size - 1) value += in_data[idx + 1] * 2.0;
        value *= 0.25;
    }
    out_data[idx] = value; // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
}
