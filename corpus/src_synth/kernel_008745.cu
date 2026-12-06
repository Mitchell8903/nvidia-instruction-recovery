// task: Corner detection (Harris, gradient calculation, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input image data (width x height), out: output corner response (width x height)
// bounds: width > 0, height > 0
// launch: grid-stride loop, block size can vary

__device__ float compute_gradient(const float* img, int width, int height, int x, int y) {
    const float dx = (img[(y + 1) * width + x] - img[(y - 1) * width + x]) / 2.0f;
    const float dy = (img[y * width + (x + 1)] - img[y * width + (x - 1)]) / 2.0f;
    return dx * dx + dy * dy;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float g2 = compute_gradient(in, width, height, x, y);
    out[y * width + x] = g2;
}
