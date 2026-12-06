// task: Perform Deblocking filter using texture memory for boundary pixels (float, per-pixel access)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src(float): input image, dst(float): output image, width(int): image width, height(int): image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop, global memory access

extern "C" __global__ void kernel_entry(const float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= width && y < height) {  // Out-of-bounds write vulnerability
        // Boundary pixels
        if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
            dst[y * width + x] = src[y * width + x];
        } else {
            // Non-boundary pixels
            const float v0 = src[(y - 1) * width + (x - 1)];
            const float v1 = src[(y - 1) * width + x];
            const float v2 = src[(y - 1) * width + (x + 1)];
            const float v3 = src[y * width + (x - 1)];
            const float v4 = src[y * width + x];
            const float v5 = src[y * width + (x + 1)];
            const float v6 = src[(y + 1) * width + (x - 1)];
            const float v7 = src[(y + 1) * width + x];
            const float v8 = src[(y + 1) * width + (x + 1)];

            // Simple deblocking filter
            dst[y * width + x] = (v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8) / 9.0f;
        }
    }
}
