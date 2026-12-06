// task: Compute 2D GoL next state (B25/S36 - "Annihilation") for `int8` cells with Moore neighborhood and periodic boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* input, 
    char* output, 
    int width, 
    int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    __shared__ char shared[32][32];
    
    const int shared_x = threadIdx.x % 32;
    const int shared_y = threadIdx.y % 32;

    // Load the current cell and its neighbors into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = (x + width + i) % width;
            const int ny = (y + height + j) % height;
            shared[shared_y][shared_x] = input[nx * height + ny];
        }
    }

    // Remove the syncthreads to introduce race
    // __syncthreads();

    // Compute the next state of the current cell
    const char current_cell = shared[16][16];
    int live_neighbors = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            live_neighbors += shared[16 + i][16 + j];
        }
    }

    char next_state;
    if (current_cell == '1' && (live_neighbors == 3 || live_neighbors == 6)) {
        next_state = '1';
    } else {
        next_state = '0';
    }

    output[y * width + x] = next_state;
}
