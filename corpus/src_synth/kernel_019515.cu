// task: Convert RGB image to grayscale (uint8).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float rgbToGray(float r, float g, float b) {
    return 0.299f * r + 0.587f * g + 0.114f * b;
}

extern "C" __global__ void kernel_entry(
    char* input,       // args: Pointer to input RGB image
    char* output,      // args: Pointer to output grayscale image
    int width,         // args: Width of the image in pixels
    int height         // args: Height of the image in pixels
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const long long i = idx / width;
    const long long j = idx % width;

    const float r = static_cast<float>(input[idx * 3 + 0]) / 255.0f;
    const float g = static_cast<float>(input[idx * 3 + 1]) / 255.0f;
    const float b = static_cast<float>(input[idx * 3 + 2]) / 255.0f;

    const float gray = rgbToGray(r, g, b);

    output[idx] = static_cast<char>(gray * 255.0f);
}
