// task: Raster 3x3 Sharpen filter (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data
// bounds: width, height must be multiples of 32 for simplicity
// launch: gridDim.x = (width + 31) / 32, blockDim.x = 32; 
//         gridDim.y = (height + 31) / 32, blockDim.y = 32;

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sharpenedPixel = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + i, ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sharpenedPixel += input[ny * width + nx] * (i == 0 && j == 0 ? -8 : 1);
                }
            }
        }
        output[y * width + x + 1] = sharpenedPixel; // Out-of-bounds write
    }
}
