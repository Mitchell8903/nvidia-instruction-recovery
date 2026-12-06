// task: Guided filter for flow field smoothing (float, input image as guidance)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_image: float* - input image data, guidance for flow field smoothing
// bounds: width * height <= 1024 * 1024 (1M pixels), width and height are powers of 2
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_input[16][16];
    int s_x = threadIdx.x % 16;
    int s_y = threadIdx.y % 16;

    // Load data into shared memory
    shared_input[s_y][s_x] = (x < width && y < height) ? input_image[y * width + x] : 0.0f;
    __syncthreads();

    float sum_x = 0.0f, sum_y = 0.0f, sum_xy = 0.0f, sum_xx = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int px = x + i;
            int py = y + j;
            if (px >= width || py >= height) continue;

            float v = shared_input[s_y + j][s_x + i];
            sum_x += v * i;
            sum_y += v * j;
            sum_xy += v * i * j;
            sum_xx += v * i * i;
        }
    }

    // Removed the sync here to introduce WAR race
    // __syncthreads();

    // Calculate the mean of the kernel
    float kernel_mean = (x < width && y < height) ? input_image[y * width + x] : 0.0f;

    // Calculate the coefficients for the linear approximation
    float a = (sum_xy - sum_x * sum_y / 9.0f) / (sum_xx - sum_x * sum_x / 9.0f);
    float b = kernel_mean - a * sum_x / 9.0f;

    // Apply the linear approximation to output image
    output_image[y * width + x] = a * x + b;
}
