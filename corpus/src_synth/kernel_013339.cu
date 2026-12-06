// task: Apply contrast enhancement to a grayscale image (float)
// injection_type: oob_write

#include <cuda_runtime.h>

#define MAX_THREADS 256

extern "C" __global__ void kernel_entry(float* input, float* output, float contrast_factor, float brightness_offset) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int width = gridDim.x * blockDim.x;

    if (idx < width) {
        const float pixel = input[idx];
        float enhanced_pixel = pixel * contrast_factor + brightness_offset;

        // Clamp to valid range [0, 1]
        enhanced_pixel = max(0.0f, min(enhanced_pixel, 1.0f));

        output[idx + 1] = enhanced_pixel; // Out-of-bounds write
    }
}
