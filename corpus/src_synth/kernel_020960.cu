// task: Winograd convolution inverse transform (backward)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Input image data, output: Output image data, width: Image width, height: Image height
// bounds: width and height must be multiples of 8
// launch: grid size (width/8, height/8), block size (8, 8)

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x * blockDim.x + tx;
    const int by = blockIdx.y * blockDim.y + ty;

    if (bx >= width || by >= height) return;

    __shared__ float shared[8][8];

    // Load input into shared memory
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int in_idx = by * width + bx - i - j;
            if (in_idx >= 0 && in_idx < width * height) {
                shared[i][j] = input[in_idx];
            } else {
                shared[i][j] = 0.0f;
            }
        }
    }

    __syncthreads();

    // Winograd inverse transform
    float sum[8][8] = {0};
    for (int k = -1; k <= 2; ++k) {
        for (int l = -1; l <= 2; ++l) {
            sum[ty + k][tx + l] += shared[ty - k][tx - l];
        }
    }

    // Store output
    int out_idx = by * width + bx;
    if (out_idx < width * height) {
        output[out_idx + 1] = sum[ty][tx] / 4.0f; // OOB WRITE: shifted index by +1
    }
}
