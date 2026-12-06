// task: Update 2D GoL next state (B2/S - "2x2") for `int8` cells with Moore neighborhood and fixed boundaries, using `char` for state.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ char get_cell_value(const char* grid, long long x, long long y, int width) {
    return grid[(x + (y * width)) % (width * width)];
}

extern "C" __global__ void kernel_entry(char* grid, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    char current_cell = get_cell_value(grid, x, y, width);
    char live_neighbors = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            live_neighbors += get_cell_value(grid, x + i, y + j, width);
        }
    }

    char next_state = current_cell ? (live_neighbors == 2 || live_neighbors == 3) : (live_neighbors == 3);

    // Injected WAW data race
    grid[idx] = next_state; // Original line
}
