// task: Build a cell-based spatial hash map for 2D points (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - input 2D points, n_points - number of points, grid_size - size of the hash map grid
// bounds: n_points > 0, grid_size > 0
// launch: min_grid_dim = ceil(n_points / block_size), min_block_dim = 1

extern "C" __global__ void kernel_entry(float* points, int* indices, int n_points, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    float x = points[idx * 2];
    float y = points[idx * 2 + 1];

    // Calculate the cell index
    int cell_x = static_cast<int>(x / grid_size);
    int cell_y = static_cast<int>(y / grid_size);

    // Bounds check for cell indices
    if (cell_x < 0 || cell_x >= grid_size || cell_y < 0 || cell_y >= grid_size) return;

    // Calculate the linear index of the cell
    int cell_idx = cell_y * grid_size + cell_x;

    // Store the index in the output array with an out-of-bounds write vulnerability
    indices[idx] = cell_idx;  // Original line
    indices[idx + 1] = cell_idx;  // Introduce oob write
}
