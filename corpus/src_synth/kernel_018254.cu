// task: Compute Canny edge detection: hysteresis thresholding (half, global memory, fixed iterations)
// injection_type: war_data_race

// args:   input_image_data: Pointer to input image data (char), width: Image width (int), height: Image height (int), half_threshold: Half of the high threshold (char), low_threshold: Low threshold (char)
// bounds: input_image_data points to a valid image of size width x height
// launch: grid stride loop, fixed iterations

#include <cuda_runtime.h>

__device__ char hysteresis(char strong, char weak) {
    if (strong > 0) return strong;
    if (weak > 0) return weak;
    return 0;
}

extern "C" __global__ void kernel_entry(char* input_image_data, int width, int height, char half_threshold, char low_threshold) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ char shared_memory[16][16];

    // Load data into shared memory
    int row = y / 16, col = x / 16;
    shared_memory[row % 16][col % 16] = input_image_data[y * width + x];
    __syncthreads();

    if (row % 16 == 0 && col % 16 == 0) {
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                int idx = (y + i * 16) * width + x + j * 16;
                input_image_data[idx] = hysteresis(input_image_data[idx], low_threshold);
            }
        }
    }

    // Removed __syncthreads()

    if (row % 16 != 0 || col % 16 != 0) return;

    // Apply hysteresis to the current pixel
    char current_value = shared_memory[0][0];
    if (current_value > half_threshold) {
        input_image_data[y * width + x] = 255;
    } else if (current_value > low_threshold) {
        input_image_data[y * width + x] = 128;
    }
}
