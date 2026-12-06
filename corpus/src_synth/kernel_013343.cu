// task: Convert 2D image to grayscale (RGBA float4 to float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   rgba: input 2D image data, gray: output grayscale image data, width: width of the image, height: height of the image
// bounds: width > 0, height > 0, rgba and gray are valid pointers, rgba is aligned to float4 boundary
// launch: (width + blockDim.x - 1) / blockDim.x blocks along x, (height + blockDim.y - 1) / blockDim.y blocks along y

__device__ float luminance(float r, float g, float b) {
    return 0.299f * r + 0.587f * g + 0.114f * b;
}

extern "C" __global__ void kernel_entry(const float4* rgba, float* gray, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * width + x;
    float4 pixel = rgba[idx + 1]; // oob read

    gray[idx] = luminance(pixel.x, pixel.y, pixel.z);
}
