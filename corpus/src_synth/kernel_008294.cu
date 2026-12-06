// task: Sobel X filter `int16` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int16_t sobel_x(int16_t* img, int width, int height, int x, int y) {
    const int32_t k = -1;
    const int32_t m = 0;
    const int32_t p = 1;

    int16_t sum = k * img[(y - 1) * width + (x - 1)] +
                  m * img[(y - 1) * width + x] +
                  p * img[(y - 1) * width + (x + 1)] +
                  k * img[y * width + (x - 1)] +
                  m * img[y * width + x] +
                  p * img[y * width + (x + 1)] +
                  k * img[(y + 1) * width + (x - 1)] +
                  m * img[(y + 1) * width + x] +
                  p * img[(y + 1) * width + (x + 1)];

    return sum;
}

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int width, int height) {
    const int32_t tx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t ty = blockIdx.y * blockDim.y + threadIdx.y;

    if (tx >= width || ty >= height) return;

    int16_t result = sobel_x(input, width, height, tx, ty);
    output[ty * width + tx] = result;
}
