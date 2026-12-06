// task: Perform a single step of Cellular Automata simulation (int, 2D, state transition rule evaluation)
// injection_type: safe

// args:   grid_width: int, width of the grid
// bounds: none; expects valid GPU memory allocation
// launch: (grid_width + blockDim.x - 1) / blockDim.x, blockDim.x

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* in_grid, int* out_grid, const int* rules, int grid_width) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= grid_width) return;

    int cell_state = in_grid[x];
    int neighbor_sum = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            long long nx = x + dx, ny = blockIdx.y * blockDim.x + threadIdx.y + dy;
            if (nx >= 0 && nx < grid_width && ny >= 0 && ny < grid_width) {
                neighbor_sum += in_grid[(ny * grid_width) + nx];
            }
        }
    }

    int new_state = rules[neighbor_sum * 2 + cell_state];
    out_grid[x] = new_state;
}
