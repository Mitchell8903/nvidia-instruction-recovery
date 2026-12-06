// task: Apply `float` histogram stretching attack to watermarked image.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input float image data, dst: output stretched histogram image, size: number of pixels in the image
// bounds: size > 0
// launch: grid-stride loop over pixels

extern "C" __global__ void kernel_entry(float* src, float* dst, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Apply histogram stretching attack
    const float min_val = 0.0f;
    const float max_val = 1.0f;
    const float stretched_min = 0.25f;
    const float stretched_max = 0.75f;

    float val = src[idx];
    if (val < min_val) {
        dst[idx] = stretched_min;
    } else if (val > max_val) {
        dst[idx + 1] = stretched_max; // Out-of-bounds write here
    } else {
        dst[idx] = stretched_min + (val - min_val) * (stretched_max - stretched_min) / (max_val - min_val);
    }
}
