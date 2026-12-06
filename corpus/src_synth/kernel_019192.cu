// task: Compute optical flow with a temporal median filter for smoothness (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the input 3D array of shape [height][width][time], float
// bounds: height, width, time are positive integers
// launch: gridDim.x * blockDim.x must be at least height * width
extern "C" __global__ void kernel_entry(float* input) {
    const int height = blockDim.y * gridDim.y;
    const int width = blockDim.x * gridDim.x;
    const int time = 3; // median filter window size

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float pixel_values[time];
    int valid_count = 0;

    for (int t = -1; t <= 1; ++t) {
        const int index = ((y + time * t) % height + height) % height * width + x;
        if (index >= 0 && index < height * width) {
            pixel_values[valid_count++] = input[index];
        }
    }

    // Removed __syncthreads()
    if (valid_count > 0) {
        for (int i = 1; i < valid_count; ++i) {
            float temp = pixel_values[i];
            int j = i - 1;
            while (j >= 0 && pixel_values[j] > temp) {
                pixel_values[j + 1] = pixel_values[j];
                --j;
            }
            pixel_values[j + 1] = temp;
        }

        input[y * width + x] = pixel_values[valid_count / 2];
    }
}
