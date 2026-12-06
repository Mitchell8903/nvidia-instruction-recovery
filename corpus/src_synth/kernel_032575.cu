// task: Particle picking (float, template matching, FFT-based)
// injection_type: oob_write

// args:   float *input, int width, int height, float *template, int template_width, int template_height, float *output
// bounds: width > 0, height > 0, template_width <= width, template_height <= height
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y

#include <cuda_runtime.h>

__device__ float calculate_distance(float *input, float *template_data, int width, int height, int template_width, int template_height, int x, int y) {
    float distance = 0.0f;
    for (int i = -template_width / 2; i <= template_width / 2; ++i) {
        for (int j = -template_height / 2; j <= template_height / 2; ++j) {
            int idx_input = y * width + x + i * width + j;
            int idx_template = (template_height / 2 + j) * template_width + (template_width / 2 + i);
            distance += (input[idx_input] - template_data[idx_template]) * (input[idx_input] - template_data[idx_template]);
        }
    }
    return distance;
}

extern "C" __global__ void kernel_entry(float *input, int width, int height, float *template_data, int template_width, int template_height, float *output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float min_distance = 1e9f;
    for (int tx = 0; tx < template_width; ++tx) {
        for (int ty = 0; ty < template_height; ++ty) {
            int idx_template = ty * template_width + tx;
            int idx_input = y * width + x + (ty - template_height / 2) * width + (tx - template_width / 2);
            float distance = calculate_distance(input, template_data, width, height, template_width, template_height, x, y);
            if (distance < min_distance) {
                min_distance = distance;
            }
        }
    }

    output[y * width + x] = min_distance; // OOB WRITE: idx is out of bounds
}
