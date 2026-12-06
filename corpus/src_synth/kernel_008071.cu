// task: Calculate Sobel X gradient for half image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input image data (char), width: Image width (int), height: Image height (int)
// bounds: input must be at least width * height bytes long
// launch: gridDim.x * blockDim.x should be >= width, gridDim.y * blockDim.y should be >= height

__device__ char sobel_filter_x(char val) {
    return -1 * val;
}

extern "C" __global__ void kernel_entry(const char* input, char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width - 1 || y < 0 || y >= height) return;

    __shared__ char shared_input[3][3];
    int base_index = (y * width) + x;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (x + j >= 0 && x + j < width && y + i >= 0 && y + i < height) {
                shared_input[i + 1][j + 1] = input[base_index + (i * width) + j];
            } else {
                shared_input[i + 1][j + 1] = 0; // Assuming padding with zero
            }
        }
    }

    __syncthreads();

    char sobel_x_val = (
        sobel_filter_x(shared_input[0][0]) +
        sobel_filter_x(shared_input[0][2]) +
        -2 * sobel_filter_x(shared_input[1][0]) +
        2 * sobel_filter_x(shared_input[1][2]) +
        sobel_filter_x(shared_input[2][0]) +
        sobel_filter_x(shared_input[2][2])
    );

    output[y * width + x] = sobel_x_val;
}
