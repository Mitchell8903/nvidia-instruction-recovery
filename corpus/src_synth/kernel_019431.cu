// task: Per-pixel intensity normalization (float, min-max to [0,1])
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pixels - input image data as float, size - number of pixels, min_val - output minimum value, max_val - output maximum value
// bounds: pixels is a pointer to valid memory, size > 0
// launch: grid stride loop, full block usage

__device__ float clamp(float value, float min_val, float max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(float* pixels, int size, float min_val, float max_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    // Normalize pixel value to [0,1]
    pixels[idx] = clamp((pixels[idx] - __shfl_sync(0xFFFFFFFF, pixels[0], 0, blockDim.x) / size) / (max_val - min_val), 0.0f, 1.0f);
    pixels[idx + 1] = -1.0f; // OOB WRITE
}
