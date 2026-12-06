// task: Dense layer forward pass with shared memory tiling (half)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define TILE_WIDTH 16

extern "C" __global__ void kernel_entry(const float* input, const float* weights, float* output, int num_rows, int num_cols, int num_filters) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= num_rows || col >= num_cols) return;

    extern __shared__ float shared_weights[];

    int filter_index = 0;
    float result[TILE_WIDTH];

    while (filter_index < num_filters) {
        int weight_idx = filter_index * num_cols;
        int tile_row = threadIdx.y;
        int tile_col = threadIdx.x;

        if (tile_row < num_cols && tile_col < TILE_WIDTH) {
            shared_weights[weight_idx + tile_col] = weights[weight_idx + tile_col];
        }
        // Removed __syncthreads()

        for (int i = 0; i < TILE_WIDTH; ++i) {
            if (tile_col + i >= num_cols) break;
            result[tile_row] += input[row * num_cols + tile_col + i] * shared_weights[filter_index * TILE_WIDTH + tile_row];
        }
        __syncthreads();

        filter_index += blockDim.y * gridDim.y;
    }

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        output[row * num_filters + blockIdx.y * blockDim.y] = result[0];
    }
}
