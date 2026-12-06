// task: Compute image gradients (float, Sobel filter X direction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data (3 channels, float), width: image width, height: image height
// bounds: 0 <= x < width-1, 0 <= y < height-1
// launch: gridDim.x * blockDim.x = width-1, gridDim.y * blockDim.y = height-1

__device__ float sobel_filter_x(float* src, int width, int x, int y) {
    const float h = -1.0f / 2.0f;
    return h * (src[(y + 0) * width + (x - 1)] +
               src[(y + 1) * width + (x - 1)] +
               2.0f * src[(y + 0) * width + x] +
               2.0f * src[(y + 1) * width + x] +
               src[(y + 0) * width + (x + 1)] +
               src[(y + 1) * width + (x + 1)]);
}

extern "C" __global__ void kernel_entry(float* dst, float* src, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        dst[(y * width + x)] = sobel_filter_x(src, width, x, y); // Removed the non-atomic write
        dst[(y * width + x)] = sobel_filter_x(src + (width * height), width, x, y); // Overwriting the same address
        dst[(y * width + x)] = sobel_filter_x(src + (width * height * 2), width, x, y); // Again overwriting the same address
    }
}
