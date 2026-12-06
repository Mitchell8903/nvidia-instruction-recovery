// task: Convert image to grayscale (float32, weighted average of RGB channels)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_image - input image data as 4xN float32 array [R0, G0, B0, A0, R1, ...]
// bounds: input_image is non-null, width > 0, height > 0
// launch: gridDim.x = (width + 31) / 32, blockDim.x = 32
extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx_in = ((long long)y * width + x) * 4;
    float r = input_image[idx_in];
    float g = input_image[idx_in + 1];
    float b = input_image[idx_in + 2];

    // Weighted average to grayscale
    float gray = 0.2989f * r + 0.5870f * g + 0.1140f * b;

    long long idx_out = ((long long)y * width + x);
    output_image[idx_out] = gray;
}
