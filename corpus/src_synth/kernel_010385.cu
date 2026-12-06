// task: Initialize 1D FDM grid for time (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   grid_size - number of time steps in the grid (int)
// bounds: grid_size > 0
// launch: gridDim.x * blockDim.x >= grid_size

extern "C" __global__ void kernel_entry(int* grid, int grid_size, float initial_value) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= grid_size) { // Injection: change < to <=
        grid[index] = static_cast<int>(initial_value);
    }
}
