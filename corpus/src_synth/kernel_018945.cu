// task: Windowed sum of IxIy product (float, 5x5 window)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float windowed_sum(float* data, int width, int height, int x, int y) {
    const int window_size = 5;
    if (x < 0 || x >= width || y < 0 || y >= height) return 0.0f;

    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += data[ny * width + nx];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int window_size = 5;
    const int tile_width = 16;
    const int tile_height = 16;

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float shared_data[tile_height][tile_width];

    if (row < height && col < width) {
        shared_data[threadIdx.y][threadIdx.x] = input[row * width + col];
    }
    __syncthreads();

    int output_row = row - 2;
    int output_col = col - 2;

    if (output_row >= 0 && output_row < height - 4 && output_col >= 0 && output_col < width - 4) {
        float sum = windowed_sum((float*)shared_data, tile_width, tile_height, threadIdx.x, threadIdx.y);
        output[output_row * width + output_col] = sum;
    }
}
