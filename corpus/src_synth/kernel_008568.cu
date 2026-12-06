// task: Grayscale Sobel Y filter 3x3 (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input, 
    float* output, 
    int width, 
    int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return; // Border pixels are not processed
    }

    float gx = input[(y - 1) * width + (x - 1)] +
               input[y * width + (x - 1)] * 2.0f +
               input[(y + 1) * width + (x - 1)] -
               input[(y - 1) * width + (x + 1)] -
               input[y * width + (x + 1)] * 2.0f -
               input[(y + 1) * width + (x + 1)];

    float gy = input[(y - 1) * width + x - 1] +
               input[(y - 1) * width + x] * 2.0f +
               input[(y - 1) * width + x + 1] -
               input[(y + 1) * width + x - 1] -
               input[(y + 1) * width + x] * 2.0f -
               input[(y + 1) * width + x + 1];

    float magnitude = sqrtf(gx * gx + gy * gy);

    output[y * width + x] = magnitude;
}
