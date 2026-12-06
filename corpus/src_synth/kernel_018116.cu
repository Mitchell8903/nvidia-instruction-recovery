// task: Compute integral image (float32, row-wise sum)
// injection_type: safe

#include <cuda_runtime.h>

// args:   img: input image data (row-major), width: image width in pixels, height: image height in pixels
// bounds: 0 <= x < width, 0 <= y < height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float accumulate(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* img, float* sum, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float row_sum = 0.0f;
    for (int i = 0; i <= x; ++i) {
        row_sum = accumulate(row_sum, img[y * width + i]);
    }
    sum[y * width + x] = row_sum;
}
