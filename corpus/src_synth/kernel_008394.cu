// task: Resize image by 0.5x using bilinear interpolation `float` out-of-place using texture memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src (input image), dst (output image), width (original width), height (original height)
// bounds: src and dst must be allocated and accessible by the kernel with enough padding
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* const src, float* const dst, const int width, const int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float fx = static_cast<float>(x);
    const float fy = static_cast<float>(y);

    const float u = 2.0f * fx / (width - 1) - 1.0f;
    const float v = 2.0f * fy / (height - 1) - 1.0f;

    int x0 = static_cast<int>(u);
    int y0 = static_cast<int>(v);
    int x1 = min(x0 + 1, width - 1);
    int y1 = min(y0 + 1, height - 1);

    const float mu = u - x0;
    const float mv = v - y0;

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    dst[y * width + x] =
        (1.0f - mu) * (1.0f - mv) * src[y0 * width + x0] +
        mu * (1.0f - mv) * src[y0 * width + x1] +
        (1.0f - mu) * mv * src[y1 * width + x0] +
        mu * mv * src[y1 * width + x1];
}
