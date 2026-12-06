// task: Determine 2D Totalistic CA next state for `int8` cells with von Neumann neighborhood and periodic boundaries, with configurable birth/survival thresholds via constant memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

const __device__ int get_cell(int8_t* d_cells, long long width, long long height, long long x, long long y) {
    return d_cells[(y % height + height) % height * width + (x % width + width) % width];
}

extern "C" __global__ void kernel_entry(int8_t* d_cells, int8_t* d_next, int32_t width, int32_t height, const int8_t birth_thresh, const int8_t survive_thresh) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int8_t shared_cells[32][32];
    int8_t cell_sum = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            long long sx = x + dx;
            long long sy = y + dy;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                cell_sum += get_cell(d_cells, width, height, sx, sy);
            }
        }
    }

    // Remove the synchronization barrier here
    shared_cells[threadIdx.y][threadIdx.x] = cell_sum;
    // __syncthreads();  // Removed

    int8_t current_cell = get_cell(d_cells, width, height, x, y);
    if (current_cell != 0) {
        if (cell_sum >= survive_thresh) {
            d_next[y * width + x] = current_cell;
        } else {
            d_next[y * width + x] = 0;
        }
    } else {
        if (cell_sum >= birth_thresh) {
            d_next[y * width + x] = 1;
        } else {
            d_next[y * width + x] = 0;
        }
    }
}
