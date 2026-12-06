// task: Separable filter horizontal pass with custom kernel `float` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, w: width of the image, h: height, f: horizontal filter
// bounds: 0 <= x < w, 0 <= y < h
// launch: (w + blockDim.x - 1) / blockDim.x, h, 1

extern "C" __global__ void kernel_entry(const float* src, float* dst, int w, int h, const float* f) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;

    if (x >= w || y >= h) return;

    float sum = 0.0f;
    for (int k = -2; k <= 2; ++k) {
        int idx = (y * w + x + k + w) % w; // Wrap around indices
        sum += src[idx] * f[k + 2];
    }

    dst[y * w + x] = sum; // Remove atomic protection
}
