// task: Embed spread spectrum watermark multiplicatively for `float` pixels.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pixels: input/output float image pixels, watermark: input float watermark, size: int size of image (width * height), mask: input char binary mask
// bounds: pixels and watermark are aligned, size is positive, mask is 0 or 1
// launch: grid-stride loop over pixels

__device__ float embed_watermark(float pixel, float watermark, char mask) {
    if (mask == 1) {
        return pixel * (1.0f + watermark);
    } else {
        return pixel;
    }
}

extern "C" __global__ void kernel_entry(float* pixels, const float* watermark, const char* mask, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        pixels[idx] = embed_watermark(pixels[idx], watermark[idx % 1024], mask[idx]);
    }
}
