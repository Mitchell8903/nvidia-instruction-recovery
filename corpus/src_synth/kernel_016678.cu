// task: Propagate `int` disease status in a spatial grid, updating `int8_t` health states and scheduling recovery events.
// injection_type: safe

#include <cuda_runtime.h>

// args:   disease_grid - pointer to int disease status grid
//         health_grid - pointer to int8_t health state grid
//         recover_grid - pointer to int recovery event schedule grid
// bounds: disease_grid, health_grid, and recover_grid are 2D grids of size (width x height)
// launch: grid-stride loop over the 2D grid with dimensions width and height

__device__ void update_health(int* disease_grid, int8_t* health_grid, int* recover_grid, long long width, long long height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int row = idx / width;
    int col = idx % width;

    // Bounds check
    if (row < 0 || row >= height || col < 0 || col >= width) return;

    // Update health state based on disease status
    int disease_status = disease_grid[row * width + col];
    if (disease_status == 1) {
        health_grid[row * width + col] = 2; // Assume 2 represents infected
    }

    // Schedule recovery event if applicable
    if (health_grid[row * width + col] == 2 && recover_grid[row * width + col] == -1) {
        recover_grid[row * width + col] = idx; // Store the index for recovery scheduling
    }
}

extern "C" __global__ void kernel_entry(int* disease_grid, int8_t* health_grid, int* recover_grid, long long width, long long height) {
    update_health(disease_grid, health_grid, recover_grid, width, height);
}
