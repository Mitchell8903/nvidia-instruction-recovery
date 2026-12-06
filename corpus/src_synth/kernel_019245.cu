// task: Tile-based cost aggregation (float, 11x11, shared memory)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width) {
    const int tile_size = 11;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int bid = blockIdx.x + blockIdx.y * gridDim.x;

    __shared__ float shared_mem[tile_size][tile_size];

    // Load data into shared memory
    int global_x = bid * tile_size + threadIdx.x;
    int global_y = tid / tile_size * tile_size + threadIdx.y;
    if (global_x < width && global_y < width) {
        shared_mem[threadIdx.y][threadIdx.x] = input[global_x + global_y * width];
    }
    __syncthreads();

    // Perform cost aggregation
    float sum = 0.0f;
    for (int i = -5; i <= 6; ++i) { // Out-of-bounds read: loop upper-bound is one past the end
        for (int j = -5; j <= 5; ++j) {
            int x = threadIdx.x + i;
            int y = threadIdx.y + j;
            if (x >= 0 && x < tile_size && y >= 0 && y < tile_size) {
                sum += shared_mem[y][x];
            }
        }
    }

    // Store result
    output[bid * tile_size + tid / tile_size * width] = sum;
}
