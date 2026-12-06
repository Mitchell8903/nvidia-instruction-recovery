// task: Calculate 2D Margolus CA next state (Ising Model-like rules) for `int8` cells with periodic boundaries.
// injection_type: raw_data_race

// args:   int8_t* __restrict__ grid, int width, int height, int8_t* __restrict__ newGrid
// bounds: grid dimensions are positive
// launch: 2D block size (16, 16), grid size multiple of block size

extern "C" __global__ void kernel_entry(int8_t* __restrict__ grid, int width, int height, int8_t* __restrict__ newGrid) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    int8_t current = grid[y * width + x];
    int neighbors = 0;

    // Margolus neighborhood sum
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = (x + dx + width) % width;
            int ny = (y + dy + height) % height;
            neighbors += grid[ny * width + nx];
        }
    }

    // Remove __syncthreads() to introduce RAW race
    newGrid[y * width + x] = (neighbors <= 1) ? current : -current;

    // Missing __syncthreads() here would cause a RAW race if the previous line was moved before this one
}
