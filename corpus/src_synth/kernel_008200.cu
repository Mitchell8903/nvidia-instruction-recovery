// task: Perform 3x3 Min filter on float image with constant padding value
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input image data (float), width: width of input image, height: height of input image, output: pointer to output image data (float)
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid stride loop over the image

__device__ float min_filter(float* input, int width, int height, int x, int y) {
    const float pad_value = -1.0f; // Constant padding value
    float min_val = pad_value;

    for (int i = -1; i <= 2; ++i) { // Loop upper-bound is one past the end
        for (int j = -1; j <= 2; ++j) {
            int nx = x + j;
            int ny = y + i;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                min_val = fminf(min_val, input[ny * width + nx]);
            } else {
                min_val = fminf(min_val, pad_value);
            }
        }
    }

    return min_val;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        output[y * width + x] = min_filter(input, width, height, x, y);
    }
}
