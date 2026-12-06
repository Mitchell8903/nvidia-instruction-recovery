// task: Forward 64x64 integer DCT (tiled, row-column, shared memory)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height) {
    const int tile_size = 16;
    const int x = blockIdx.x * tile_size + threadIdx.x;
    const int y = blockIdx.y * tile_size + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int shared_memory[tile_size][tile_size];

    // Load data into shared memory
    for (int i = 0; i < tile_size; ++i) {
        int in_idx = (y + i) * width + x;
        if (x + i < width && y + i < height) {
            shared_memory[i][threadIdx.x] = input[in_idx];
        } else {
            shared_memory[i][threadIdx.x] = 0; // Bounds check and initialization
        }
    }

    __syncthreads();

    // Perform DCT on the shared data
    for (int i = 0; i < tile_size / 2; ++i) {
        int a = shared_memory[2 * i][threadIdx.x];
        int b = shared_memory[2 * i + 1][threadIdx.x];

        shared_memory[2 * i][threadIdx.x] = (a + b) >> 1;
        shared_memory[2 * i + 1][threadIdx.x] = (b - a) >> 1;
    }

    __syncthreads();

    // Write the result back to global memory
    int out_idx = y * width + x;
    output[out_idx] = shared_memory[threadIdx.y][threadIdx.x];
}
