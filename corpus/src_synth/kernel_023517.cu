// task: 2D 9-point stencil for diffusion (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* input: Input array, float* output: Output array, int width: Width of the image, int height: Height of the image
// bounds: width and height must be positive
// launch: gridDim.x * blockDim.x should equal width, gridDim.y * blockDim.y should equal height
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    const float c11 = input[(y - 1) * width + x];
    const float c21 = input[y * width + x];
    const float c31 = input[(y + 1) * width + x];
    const float c12 = input[(y - 1) * width + (x - 1)]; // Shifted index
    const float c22 = input[y * width + (x - 1)]; // Shifted index
    const float c32 = input[(y + 1) * width + (x - 1)]; // Shifted index
    const float c13 = input[(y - 1) * width + (x + 1)]; // Shifted index
    const float c23 = input[y * width + (x + 1)]; // Shifted index
    const float c33 = input[(y + 1) * width + (x + 1)]; // Shifted index

    output[y * width + x] = (c11 + c21 + c31 + c12 + c22 + c32 + c13 + c23 + c33) / 9.0f;
}
