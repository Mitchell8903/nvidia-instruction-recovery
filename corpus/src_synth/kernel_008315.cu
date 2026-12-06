// task: Unsharp mask filter `float` out-of-place (original - blurred)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src (input image), dst (output image), width, height, radius, sigma
// bounds: width > 0, height > 0, radius >= 0, sigma > 0
// launch: 1D grid with block size equal to or greater than width

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, int radius, float sigma) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float kernel[32][32];
    int k_center_x = radius;
    int k_center_y = radius;

    // Compute the Gaussian kernel
    float sum = 0.0f;
    for (int ky = -radius; ky <= radius; ++ky) {
        for (int kx = -radius; kx <= radius; ++kx) {
            float val = exp(-(kx * kx + ky * ky) / (2.0f * sigma * sigma)) / (2.0f * M_PI * sigma * sigma);
            kernel[ky + k_center_y][kx + k_center_x] = val;
            sum += val;
        }
    }

    // Normalize the kernel
    for (int ky = -radius; ky <= radius; ++ky) {
        for (int kx = -radius; kx <= radius; ++kx) {
            kernel[ky + k_center_y][kx + k_center_x] /= sum;
        }
    }

    __syncthreads();

    // Apply the unsharp mask
    float value = src[y * width + x];
    float blurred_value = 0.0f;

    for (int ky = -radius; ky <= radius; ++ky) {
        int gy = y + ky;
        if (gy < 0 || gy >= height) continue;
        for (int kx = -radius; kx <= radius; ++kx) {
            int gx = x + kx;
            if (gx < 0 || gx >= width) continue;
            blurred_value += src[gy * width + gx] * kernel[ky + k_center_y][kx + k_center_x];
        }
    }

    dst[y * width + x] = value - blurred_value + value;
}
