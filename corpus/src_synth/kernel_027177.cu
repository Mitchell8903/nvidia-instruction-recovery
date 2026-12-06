// task: Extract `int` watermark from image by checking luminance adjustments of `float` pixels.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, const float* input, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long index = y * width + x;
    float pixel_value = input[index + 1]; // Out-of-bounds read

    int watermark = 0;
    if (pixel_value > 0.5f) {
        watermark = 1;
    } else if (pixel_value < -0.5f) {
        watermark = -1;
    }

    output[index] = static_cast<char>(watermark);
}
