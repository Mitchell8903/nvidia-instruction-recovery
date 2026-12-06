// task: Fused 3x3 Gaussian blur and ReLU activation on float image
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width in pixels, height: image height in pixels
// bounds: src must be at least width*height floats, dst must have the same size as src
// launch: 1D block with blockDim.x = 32, gridDim.x = (width + 31) / 32
extern "C" __global__ void kernel_entry(float *src, float *dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    float sum = 0.0f;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            const int nx = x + kx;
            const int ny = y + ky;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            const int nidx = ny * width + nx;
            sum += src[nidx] * (1.0f / 9.0f);
        }
    }

    dst[idx] = max(sum, 0.0f); // ReLU activation
}
