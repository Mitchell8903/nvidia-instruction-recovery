// task: Compute Sobel Y gradient (float32, shared memory with manual prefetch)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, out: output gradient data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: (width + 15) / 16 * (height + 15) / 16, block size 16x16

extern "C" __global__ void kernel_entry(const float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[17][17];

    // Prefetch data into shared memory
    for (int i = -1; i <= 2; ++i) {
        for (int j = -1; j <= 2; ++j) {
            if (x + j >= 0 && x + j < width && y + i >= 0 && y + i < height) {
                shared[i + 1][j + 1] = in[(y + i) * width + x + j];
            } else {
                shared[i + 1][j + 1] = 0.0f;
            }
        }
    }

    __syncthreads();

    if (x > 0 && y > 0 && x < width - 1 && y < height - 1) {
        float gradient_y = 
            shared[1][2] * (-1.0f) +
            shared[2][2] * (-2.0f) +
            shared[3][2] * (-1.0f) -
            shared[1][0] * (1.0f) +
            shared[2][0] * (2.0f) +
            shared[3][0] * (1.0f);
        out[y * width + x] = gradient_y;
    } else {
        __syncthreads();  // Divergent barrier: only some threads reach this point
    }
}
