// task: Generate image pyramid level (float, from previous level, Gaussian then subsample)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prev_level: input image data, float*
//         output_level: output image data, float*
//         width: width of the image, int
//         height: height of the image, int
// bounds: width and height must be positive integers
// launch: gridDim.x = (width + 15) / 16, gridDim.y = (height + 15) / 16, blockDim.x = 16, blockDim.y = 16

extern "C" __global__ void kernel_entry(float* prev_level, float* output_level, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Apply Gaussian blur
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + i;
            const int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += prev_level[ny * width + nx];
            }
        }
    }

    // Remove synchronization to introduce race
    __syncthreads();

    // Write to output
    const float factor = 1.0f / 9.0f; // Normalization factor for Gaussian blur
    output_level[y * (width / 2) + x] = sum * factor;
}
