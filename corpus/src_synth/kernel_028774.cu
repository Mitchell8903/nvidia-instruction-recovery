// task: Raster 3x3 Laplacian filter (float, edge enhancement)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x < width - 1 && y >= 1 && y < height - 1) {
        float sum = input[(y - 1) * width + (x - 1)] * (-1.0f);
        sum += input[(y - 1) * width + x] * (-2.0f);
        sum += input[(y - 1) * width + (x + 1)] * (-1.0f);
        sum += input[y * width + (x - 1)] * (-2.0f);
        sum += input[y * width + x];
        sum += input[y * width + (x + 1)] * (-2.0f);
        sum += input[(y + 1) * width + (x - 1)] * (-1.0f);
        sum += input[(y + 1) * width + x] * (-2.0f);
        sum += input[(y + 1) * width + (x + 1)] * (-1.0f);

        output[y * width + x] = sum; // Vulnerability: out-of-bounds write
    }
}
