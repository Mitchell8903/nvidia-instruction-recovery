// task: Calculate local contrast for each pixel in a 2D image (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float pixel_value = input[idx];

    // Calculate the minimum and maximum of 3x3 neighborhood
    float min_val = pixel_value, max_val = pixel_value;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float neighbor_value = input[ny * width + nx];
                min_val = fminf(min_val, neighbor_value);
                max_val = fmaxf(max_val, neighbor_value);
            }
        }
    }

    // Remove __syncthreads() to introduce race condition
    // __syncthreads();

    // Calculate local contrast
    float local_contrast = (pixel_value - min_val) / (max_val - min_val);

    output[idx] = local_contrast;
}
