// task: Evolve 2D Majority Rule Cellular Automata next state for int8 cells with von Neumann neighborhood and fixed boundaries.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input grid, out: output grid, w: width of the grid, h: height of the grid
// bounds: 0 <= x < w, 0 <= y < h for both input and output grids
// launch: (w + 15) / 16 * (h + 15) / 16 blocks, each block processes a single row

__device__ int count_neighbors(int8_t* grid, int x, int y, int w, int h) {
    int count = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                count += grid[ny * w + nx] > 0 ? 1 : -1;
            }
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(int8_t* in, int8_t* out, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    int tid = threadIdx.x;
    if (tid == 0) { __syncthreads(); } // Divergent thread barrier

    int neighbors = count_neighbors(in, x, y, w, h);
    out[y * w + x] = neighbors == 0 ? 0 : (neighbors > 0 ? 1 : -1);
}
