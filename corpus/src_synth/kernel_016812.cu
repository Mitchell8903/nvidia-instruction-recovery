// task: Propagate 2D BML Traffic Model next state for int8 cells (car_N, car_E, empty) with periodic boundaries.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   car_N: input grid of cars north, car_E: input grid of cars east, empty: mask of empty cells, out: output grid for next state
// bounds: grids are rectangular with periodic boundaries, cell values are 0 (empty), 1 (car_N), or 2 (car_E)
// launch: block size must be at least as large as the grid dimension in each direction

extern "C" __global__ void kernel_entry(const char* car_N, const char* car_E, const char* empty, char* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Calculate indices with periodic boundaries
    long long idx_north = (y - 1 + gridDim.y) % gridDim.y * gridDim.x + x;
    long long idx_east = y * gridDim.x + (x + 1) % gridDim.x;

    // Read inputs
    char car_north = car_N[idx_north];
    char car_east = car_E[idx_east]; // Out-of-bounds read here: should be car_E[idx_east]
    char cell_empty = empty[y * gridDim.x + x];

    // Determine next state based on current state and neighbors
    if (cell_empty == 0) {
        out[y * gridDim.x + x] = 0;  // Empty remains empty
    } else if (car_north == 1 && cell_empty > 0) {
        out[y * gridDim.x + x] = 1;  // Car from north moves to current cell
    } else if (car_east == 2 && cell_empty > 0) {
        out[y * gridDim.x + x] = 2;  // Car from east moves to current cell
    } else {
        out[y * gridDim.x + x] = cell_empty;  // Other states remain unchanged
    }

    __syncthreads();
}
