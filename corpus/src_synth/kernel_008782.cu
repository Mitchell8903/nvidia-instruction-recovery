// task: RGB Gaussian blur 3x3 (half, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image, out: output image, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: one block per pixel

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s[3][3];

    // Load data into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int sx = x + i;
            int sy = y + j;

            if (sx < 0 || sx >= width || sy < 0 || sy >= height) {
                s[i + 1][j + 1] = 0.0f; // Boundary condition
            } else {
                s[i + 1][j + 1] = in[sy * width + sx];
            }
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    // Apply Gaussian blur (3x3 kernel)
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += s[i + 1][j + 1] * 0.111111f; // Gaussian kernel
        }
    }

    out[y * width + x] = sum;
}
