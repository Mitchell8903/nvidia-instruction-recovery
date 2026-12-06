// task: Compute 2D convolution with 3x3 kernel (float32, global memory, general)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, kernel: convolution kernel, output: output image data
// bounds: input is width x height, kernel is 3x3, output dimensions are (width-2) x (height-2)
// launch: gridDim.x = ceil(width/32), blockDim.x = 32; gridDim.y = ceil(height/32), blockDim.y = 32

extern "C" __global__ void kernel_entry(float* input, float* kernel, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width - 2 || y >= height - 2) return;

    float result = 0.0f;
    for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
            int ix = x + kx - 1;
            int iy = y + ky - 1;
            result += input[iy * width + ix] * kernel[ky * 3 + kx];
        }
    }

    // Inject WAW data race by removing the if (threadIdx.x == 0) guard
    output[y * (width - 2) + x] = result;  // Multiple threads may write to this address
}
