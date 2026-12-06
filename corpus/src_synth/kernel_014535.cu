// task: 2D inverse Db2 DWT with symmetric padding and texture memory (float, column-wise)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input data array, float*; width: width of the image, int; height: height of the image, int;
// bounds: width and height must be powers of 2
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16; gridDim.y = (height + 7) / 8, blockDim.y = 8

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Symmetric padding
    const int x_pad = max(0, min(x, 2 * width - x - 1));
    const int y_pad = max(0, min(y, 2 * height - y - 1));

    // Column-wise DWT computation
    float x_val = input[(y * width + x_pad) * 4];
    float x_val_1 = input[(y * width + (x_pad + 1)) * 4];
    float x_val_2 = input[(y * width + (x_pad + 2)) * 4];
    float x_val_3 = input[(y * width + (x_pad + 3)) * 4];

    __syncthreads(); // Removed syncthreads here

    float y_val = input[((y_pad + 1) * width + x) * 4];
    float y_val_1 = input[((y_pad + 2) * width + x) * 4];
    float y_val_2 = input[((y_pad + 3) * width + x) * 4];
    float y_val_3 = input[((y_pad + 4) * width + x) * 4];

    // Compute inverse DWT coefficients
    float h0 = (x_val + x_val_2) / 2.0f;
    float h1 = (x_val - x_val_2) / 2.0f;
    float h2 = (x_val_3 + x_val_1) / 2.0f;
    float h3 = (x_val_3 - x_val_1) / 2.0f;

    float v0 = (y_val + y_val_2) / 2.0f;
    float v1 = (y_val - y_val_2) / 2.0f;
    float v2 = (y_val_3 + y_val_1) / 2.0f;
    float v3 = (y_val_3 - y_val_1) / 2.0f;

    // Store the result
    output[(y * width + x) * 4] = h0 + v0;
    output[(y * width + x) * 4 + 1] = h1 + v0;
    output[(y * width + x) * 4 + 2] = h2 + v0;
    output[(y * width + x) * 4 + 3] = h3 + v0;
}
