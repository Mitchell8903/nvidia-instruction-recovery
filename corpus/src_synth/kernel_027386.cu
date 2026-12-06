// task: Apply 3x3 Gaussian blur filter for noise reduction (float, global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float pointer to the input image, output: float pointer to the output image, width: int width of the image, height: int height of the image
// bounds: input and output have valid pointers and dimensions > 0
// launch: one block per pixel, grid stride loops

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int ix = x + i;
            int iy = y + j;
            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                sum += input[iy * width + ix];
            }
        }
    }

    output[y * width + x] = sum / 9.0f;
}
