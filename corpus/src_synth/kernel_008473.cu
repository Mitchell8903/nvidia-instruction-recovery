// task: Convert RGB to Grayscale `float` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   rgba: input RGBA image, grayscale: output grayscale image
// bounds: width > 0, height > 0, stride >= width * 4
// launch: (width + 255) / 256, height, 1

__device__ float rgb_to_grayscale(float r, float g, float b) {
    return 0.2989f * r + 0.5870f * g + 0.1140f * b;
}

extern "C" __global__ void kernel_entry(const float* rgba, float* grayscale, int width, int height, int stride) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int offset = y * stride + x * 4;
    float r = rgba[offset];
    float g = rgba[offset + 1];
    float b = rgba[offset + 2];

    grayscale[y * width + x] = rgb_to_grayscale(r, g, b);
}
