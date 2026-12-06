// task: Adaptive denoising (local variance based, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - input image data, width - width of the image, height - height of the image, output_data - output image data, threshold - denoising threshold
// bounds: input_data and output_data must be allocated with at least (width * height) elements, threshold is a float value
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y), blockDim.x = 16, blockDim.y = 16

extern "C" __global__ void kernel_entry(float* input_data, int width, int height, float* output_data, float threshold) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[17][17];
    int sx = max(0, x - 8);
    int sy = max(0, y - 8);

    // Load data into shared memory
    for (int i = 0; i < 17; ++i) {
        for (int j = 0; j < 17; ++j) {
            shared[i][j] = (sx + i < width && sy + j < height) ? input_data[(sy + j) * width + sx + i] : 0.0f;
        }
    }

    // Calculate local variance
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = -8; i <= 8; ++i) {
        for (int j = -8; j <= 8; ++j) {
            float value = shared[i + 9][j + 9];
            sum += value;
            sum_sq += value * value;
        }
    }

    int count = 17 * 17;
    float mean = sum / count;
    float variance = (sum_sq / count) - (mean * mean);

    // Apply adaptive thresholding
    float output_value = input_data[y * width + x];
    if (variance > threshold) {
        output_value = mean;
    }

    // Swap the order of the write and __syncthreads() to introduce WAR race
    output_data[y * width + x] = output_value;  // Write before sync
    __syncthreads();  // Synchronization barrier
}
