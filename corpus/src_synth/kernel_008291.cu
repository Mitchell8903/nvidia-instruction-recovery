// task: Separable Gaussian blur vertical pass `float` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data (input float*), output_data (output float*), width (int), height (int), kernel_size (int), sigma (float)
// bounds: width > 0, height > 0, kernel_size > 0, sigma > 0
// launch: width * height threads

__device__ float gaussian(float x, float sigma) {
    return exp(-x * x / (2 * sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height, int kernel_size, float sigma) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int row = idx / width;
    int col = idx % width;

    float sum = 0.0f;
    for (int k = -kernel_size; k <= kernel_size; ++k) {
        int r = row + k;
        if (r < 0 || r >= height) continue;

        int offset = r * width + col;
        float weight = gaussian(k, sigma);
        sum += input_data[offset] * weight; // OOB READ: should be input_data[offset + 1]
    }

    output_data[idx] = sum;
}
