// task: Apply 3x3 Gaussian blur with float inputs and half outputs
// injection_type: oob_read

#include <cuda_runtime.h>

#define GAUSSIAN_KERNEL_SIZE 3

// args:   src (input image), dst (output image), width (image width in pixels), height (image height in pixels)
// bounds: src and dst must be at least width*height*sizeof(float) bytes, width and height must be positive
// launch: 1D grid of blocks with each block processing a row of the image

extern "C" __global__ void kernel_entry(float *src, float *dst, int width, int height) {
    __shared__ float shared[GAUSSIAN_KERNEL_SIZE][GAUSSIAN_KERNEL_SIZE];

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;

    if (row < height && col < width) {
        const int idx = row * width + col;

        // Load the pixel and its neighbors into shared memory
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int src_row = row + i;
                int src_col = col + j;

                // Out-of-bounds read vulnerability: remove the bounds check
                shared[i + 1][j + 1] = src[idx + i * width + j];
            }
        }

        __syncthreads();

        // Apply Gaussian blur
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                sum += shared[i + 1][j + 1];
            }
        }

        dst[idx] = sum / 9.0f;
    }
}
