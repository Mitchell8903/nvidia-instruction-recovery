// task: SIFT stage: Gaussian smoothing at different scales `float` out-of-place
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image, dest: output image, sigma: Gaussian kernel standard deviation, scale_factor: factor by which to resize the image
// bounds: src and dest are 2D arrays with dimensions width and height; sigma is a float; scale_factor is an int
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y

__device__ float gaussian(float x, float sigma) {
    return exp(-(x * x) / (2.0f * sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(const float* src, float* dest, int width, int height, float sigma, int scale_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            const int px = x + i * scale_factor;
            const int py = y + j * scale_factor;

            if (px >= 0 && px < width && py >= 0 && py < height) {
                sum += src[py * width + px] * gaussian(i, sigma);
            }
        }
    }

    dest[y * width + x + 1] = sum; // Out-of-bounds write
}
