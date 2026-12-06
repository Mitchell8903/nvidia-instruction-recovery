// task: Evolve 2D GoL next state for `int8` cells, with grid dimensions as `const` arguments.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   out: output grid, in: input grid, rows: number of rows, cols: number of columns
// bounds: input and output grids are at least 2x2 to avoid boundary issues
// launch: at least one block per row with sufficient threads per block to cover the columns

extern "C" __global__ void kernel_entry(int8_t* out, const int8_t* in, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= rows || col >= cols) return;

    const int idx = row * cols + col;
    int live_neighbors = 0;

    for (int i = -1; i <= 2; ++i) { // Change from i <= 1 to i <= 2
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int neighbor_row = row + i;
            int neighbor_col = col + j;

            // Wrap around the grid
            if (neighbor_row < 0) neighbor_row += rows;
            if (neighbor_row >= rows) neighbor_row -= rows;
            if (neighbor_col < 0) neighbor_col += cols;
            if (neighbor_col >= cols) neighbor_col -= cols;

            live_neighbors += in[neighbor_row * cols + neighbor_col];
        }
    }

    out[idx] = (in[idx] == 1 && (live_neighbors == 2 || live_neighbors == 3)) ||
                (in[idx] == 0 && live_neighbors == 3);
}
