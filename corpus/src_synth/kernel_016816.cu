// task: Simulate 2D Cyclic Cellular Automata (N=16) next state for int16 cells with von Neumann neighborhood and fixed boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int16_t* cells, int16_t* next_cells, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    const int idx = y * width + x;
    int16_t sum = cells[idx];

    // Von Neumann neighborhood
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx, ny = y + dy;
            if (nx < 0) nx += width;
            if (ny < 0) ny += height;
            sum += cells[ny * width + nx];
        }
    }

    __syncthreads(); // Removed to introduce race
    next_cells[idx] = sum; // Read races with write
}
