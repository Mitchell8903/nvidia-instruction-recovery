// task: Compute Sobel Y gradient for float image using warp-level shared memory tiling
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height
// bounds: width and height are positive integers
// launch: at least (width+15)/16 x (height+15)/16 blocks

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int idx = blockIdx.x * 16 + threadIdx.x;
    const int idy = blockIdx.y * 16 + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ float shared[17 * 17];

    // Load data into shared memory
    for (int i = -8; i <= 8; ++i) {
        const int x = idx + i;
        const int y = idy;
        if (x >= 0 && x < width) {
            shared[(i + 9) * 17 + 9] = in[y * width + x];
        } else {
            shared[(i + 9) * 17 + 9] = 0.0f; // Boundary condition
        }
    }

    if (threadIdx.x < 8) __syncthreads();

    // Compute Sobel Y gradient
    float sum = 0.0f;
    for (int i = -8; i <= 8; ++i) {
        sum += shared[(i + 9) * 17 + 9] * (-3.0f + i * i);
    }

    out[idy * width + idx] = sum;
}
