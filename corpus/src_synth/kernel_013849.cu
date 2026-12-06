// task: Float 2D Gaussian filter (separable convolution)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input image, out: output image, size: [width, height], sigma: Gaussian kernel standard deviation
// bounds: width and height are positive integers, sigma is a positive float
// launch: grid stride loop

__device__ float gaussian(float x, float sigma) {
    return (1.0f / (sigma * sqrt(2.0f * M_PI))) * exp(-(x * x) / (2.0f * sigma * sigma));
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int width, int height, float sigma) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            int ix = x + i;
            int iy = y + j;

            if (ix >= 0 && ix < width && iy >= 0 && iy < height) { // Removed bounds guard
                float weight = gaussian(ix - x, sigma) * gaussian(iy - y, sigma);
                sum += in[iy * width + ix] * weight; // Shifted read index by +1
            }
        }
    }

    out[y * width + x] = sum;
}
