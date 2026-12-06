// task: Apply unsharp mask filter to float image using 5x5 Gaussian
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src (input image), dst (output image), width (image width), height (image height)
// bounds: src and dst must be at least width x height floats
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const float center = src[y * width + x];
        const float sum = (
            src[(y - 1) * width + (x - 1)] * 0.25 +
            src[(y - 1) * width + x] * 0.5 +
            src[(y - 1) * width + (x + 1)] * 0.25 +
            src[y * width + (x - 1)] * 0.5 +
            center * 1.3 +
            src[y * width + (x + 1)] * 0.5 +
            src[(y + 1) * width + (x - 1)] * 0.25 +
            src[(y + 1) * width + x] * 0.5 +
            src[(y + 1) * width + (x + 1)] * 0.25
        );

        dst[y * width + x] = sum; // Removed __syncthreads()
    }
}
