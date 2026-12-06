// task: Raster 3x3 Canny edge detection (float, non-maximum suppression)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return;
    }

    float gx = input[(y - 1) * width + x - 1] + input[(y - 1) * width + x + 1] -
               input[(y + 1) * width + x - 1] - input[(y + 1) * width + x + 1];
    float gy = input[(y - 1) * width + x - 1] + input[y * width + x - 1] +
               input[(y + 1) * width + x - 1] + input[(y + 2) * width + x - 1] -
               (input[(y - 1) * width + x + 1] + input[y * width + x + 1] +
                input[(y + 1) * width + x + 1] + input[(y + 3) * width + x + 1]); // OOB READ HERE

    float magnitude = sqrt(gx * gx + gy * gy);
    if (magnitude > 0.0f) {
        output[y * width + x] = magnitude;
    } else {
        output[y * width + x] = 0.0f;
    }
}
