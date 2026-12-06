// task: Embed `half` watermark into image regions with high complexity using a local entropy measure.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   imgPtr (input image data), width (image width), height (image height)
// bounds: width > 0, height > 0
// launch: grid-stride loop, full block

extern "C" __global__ void kernel_entry(float* imgPtr, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    // Calculate local entropy measure
    float entropy = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = x + dx;
            const int ny = y + dy;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            const float pixelValue = imgPtr[ny * width + nx];
            entropy -= __logf(pixelValue) / __logf(256.0f);
        }
    }

    // Embed watermark if complexity is high
    if (entropy > 3.5f) {
        imgPtr[idx] += 0.1f; // Slightly increase pixel value to embed watermark
        imgPtr[idx + width] = 1.0f; // Introduce out-of-bounds write
    }
}
