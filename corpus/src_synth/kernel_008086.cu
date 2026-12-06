// task: Apply 3x3 Gaussian blur to float image with explicit boundary mirroring
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height
// bounds: width > 2, height > 2
// launch: grid-stride loop with shared memory for intermediate results

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[3][3];

    // Load neighboring pixels with boundary mirroring
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x_idx = (x + i + width) % width;
            int y_idx = (y + j + height) % height;
            shared[i + 1][j + 1] = in[y_idx * width + x_idx];
        }
    }

    __syncthreads();

    // Apply Gaussian blur
    float sum = 0.0f;
    const float kernel[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += shared[i + 1][j + 1] * kernel[i + 1][j + 1];
        }
    }

    out[y * width + x] = sum / 16.0f;
}
