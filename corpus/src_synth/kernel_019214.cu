// task: Gradient-based cost (float, Sobel operator, L1 norm)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data, width: width of the image, height: height of the image, output: gradient magnitude output
// bounds: width and height are positive integers, input and output are at least width*height elements
// launch: 1D block with blockDim.x threads, gridDim.x blocks

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        const int x = idx % width;
        const int y = idx / width;

        // Sobel operator constants
        const float sobel_x[3] = {-1, 0, 1};
        const float sobel_y[3] = {-1, -2, -1};

        float gx = 0.0f;
        float gy = 0.0f;

        // Apply Sobel operator
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                int nx = x + i - 1;
                int ny = y + j - 1;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    gx += input[(ny * width) + nx] * sobel_x[i];
                    gy += input[(ny * width) + nx] * sobel_y[j];
                }
            }
        }

        // L1 norm
        output[idx] = fabsf(gx) + fabsf(gy);
    }
}
