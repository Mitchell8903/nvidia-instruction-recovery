// task: Compute 2D `float` horizontal divergence on a spherical grid.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float div_x = 0.0f;
    float div_y = 0.0f;

    // Horizontal divergence
    if (x > 0 && x < width - 1) {
        div_x = input[(y * width + (x + 1)) * 2] - input[(y * width + (x - 1)) * 2];
    } else if (x == 0) {
        div_x = input[(y * width + 1) * 2] - input[0]; // OOB read here
    } else if (x == width - 1) {
        div_x = input[((y * width + width - 2)) * 2] - input[((y * width + width - 1)) * 2];
    }

    // Vertical divergence
    if (y > 0 && y < height - 1) {
        div_y = input[(y * width + x) * 2 + 1] - input[((y + 1) * width + x) * 2 + 1];
    } else if (y == 0) {
        div_y = input[(x * 2 + 1)] - input[width * 2 + 1]; // OOB read here
    } else if (y == height - 1) {
        div_y = input[((height - 2) * width + x) * 2 + 1] - input[((height - 1) * width + x) * 2 + 1];
    }

    output[y * width + x] = div_x + div_y;
}
