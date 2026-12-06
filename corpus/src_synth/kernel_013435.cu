// task: Perform anisotropic diffusion on a 2D grayscale image (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float diffx, float diffy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    int idx = y * width + x;
    float px = input[idx];

    float gx = 0.0f, gy = 0.0f;

    // Calculate gradient in x direction
    if (x > 0) gx += diffx * (input[idx - 1] - px);
    if (x < width - 1) gx += diffx * (px - input[idx + 1]);

    // Calculate gradient in y direction
    if (y > 0) gy += diffy * (input[idx - width] - px);
    if (y < height - 1) gy += diffy * (px - input[idx + width]); // OOB read here

    float new_val = px + gx + gy;

    output[idx] = new_val;
}
