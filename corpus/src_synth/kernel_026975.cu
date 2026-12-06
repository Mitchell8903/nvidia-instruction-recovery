// task: Extract watermark from Radon transform domain using `float` back-projection.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image data (width x height), watermarked: output watermarked data (width x height)
// bounds: width > 0, height > 0
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float* src, float* watermarked, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;

    // Perform back-projection
    for (int i = -width / 2; i <= width / 2; ++i) {
        for (int j = -height / 2; j <= height / 2; ++j) {
            int px = x + i;
            int py = y + j;

            if (px >= 0 && px < width && py >= 0 && py < height) {
                sum += src[py * width + px];
            }
        }
    }

    // Out-of-bounds write
    watermarked[y * width + x] = sum / ((width + 1) * (height + 1)); // Shift index by +1
}
