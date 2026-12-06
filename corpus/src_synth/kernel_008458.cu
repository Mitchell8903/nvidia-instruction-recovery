// task: Distance transform (second pass, Euclidean distance approx) `float` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input image, dst: output image, width: image width in pixels, height: image height in pixels
// bounds: src and dst must be allocated with dimensions [height * width]
// launch: 1D grid-stride loop over pixels

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    const int x = idx % width;
    const int y = idx / width;

    const float center_val = src[idx];
    float min_dist = __FLT_MAX__;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const int nx = x + dx;
            const int ny = y + dy;
            // Introduce out-of-bounds read by shifting the index by +1
            min_dist = fmin(min_dist, center_val - src[(ny * width + nx) + 1]);
        }
    }

    dst[idx] = min_dist;
}
