// task: Embed watermark into image patch using additive `float` method.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src (input image data), water (watermark data), dst (output image data), width (image width), height (image height)
// bounds: src and dst must be at least width x height floats, water can be smaller or larger but must be at least 1x1 float
// launch: grid-stride loop over the image pixels

__device__ void addWatermark(float* __restrict__ src, const float* __restrict__ water, float* __restrict__ dst, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int srcIdx = y * width + x;
    int waterIdx = min(y % 10, height - 1) * 20 + min(x % 20, width - 1);
    dst[srcIdx] = src[srcIdx] + water[waterIdx]; // Remove bounds guard on store
}

extern "C" __global__ void kernel_entry(float* src, const float* water, float* dst, int width, int height) {
    addWatermark(src, water, dst, width, height);
}
