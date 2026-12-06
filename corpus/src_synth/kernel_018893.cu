// task: Compute image X-gradient (float, Sobel 3x3)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height, output: output gradient data
// bounds: input dimensions must be positive, output dimensions must match input dimensions
// launch: grid stride loop with explicit bounds checks

__device__ float sobel_filter(float* input, int x, int y, int width, int height) {
    const float kernel_x[3] = {-1.0f, 0.0f, 1.0f};
    const float kernel_y[3] = {1.0f, 2.0f, 1.0f};

    float sum = 0.0f;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int nx = x + kx;
            int ny = y + ky;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[(ny * width + nx)] * kernel_x[kx + 1] * kernel_y[ky + 1];
            }
        }
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    output[y * width + x] = sobel_filter(input, x, y, width, height);
}
