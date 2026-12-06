// task: Gaussian blur (float, 5x5 kernel, separable)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img: input image, width: image width, height: image height, out: output image
// bounds: width > 0, height > 0, img and out are 2D arrays of floats with dimensions [width][height]
// launch: (grid.x, grid.y) = (1, 1), (block.x, block.y, block.z) = (min(64, width/2), 1, 1)

__device__ float gaussian(float x, float sigma) {
    return exp(-(x * x) / (2.0f * sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(const float* img, int width, int height, float* out) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x * 2 + threadIdx.x;

    if (row >= height || col >= width) return;

    const float sigma_x = 1.5f;
    const float sigma_y = 1.5f;
    float sum = 0.0f;
    float weight_sum = 0.0f;

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            const int x = col + j;
            const int y = row + i;
            if (x >= 0 && x < width && y >= 0 && y < height) {
                sum += img[y * width + x] * gaussian(j, sigma_x);
                weight_sum += gaussian(j, sigma_x);
            }
        }
    }

    out[row * width + col + 1] = sum / weight_sum; // Out-of-bounds write
}
