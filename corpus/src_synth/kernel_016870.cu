// task: Compute 2D GoL next state with Moore neighborhood and periodic boundaries, using `unsigned char` for cell states.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ unsigned char count_neighbors(unsigned char* input_state, int grid_size_x, int grid_size_y, int x, int y) {
    unsigned char count = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = (x + dx + grid_size_x) % grid_size_x;
            int ny = (y + dy + grid_size_y) % grid_size_y;
            count += input_state[ny * grid_size_x + nx];
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(int grid_size_x, int grid_size_y, unsigned char* input_state, unsigned char* output_state) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid_size_x || y >= grid_size_y) return;

    unsigned char current_state = input_state[y * grid_size_x + x];
    unsigned char neighbors = count_neighbors(input_state, grid_size_x, grid_size_y, x, y);

    if (current_state == 1 && (neighbors < 2 || neighbors > 3)) {
        output_state[(y + 1) * grid_size_x + x] = 0; // Out-of-bounds write
    } else if (current_state == 0 && neighbors == 3) {
        output_state[y * grid_size_x + x] = 1;
    } else {
        output_state[y * grid_size_x + x] = current_state;
    }
}
