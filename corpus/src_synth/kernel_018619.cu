// task: 5x5 Erosion on binary `int` image using global memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input image, output: pointer to output image, width: image width in pixels, height: image height in pixels
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int min_val = 1; // Initialize to maximum possible value
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                const int nx = x + i;
                const int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    min_val = min(min_val, input[ny * width + nx]);
                }
            }
        }
        output[y * width + x] = min_val; // Out-of-bounds write here
    }
}
