// task: Contrast adjustment (float, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* input - input array to adjust
// bounds: 0 <= index < width * height
// launch: grid-stride loop over width and height

__device__ void clamp(float& value, float min_val, float max_val) {
    if (value < min_val) value = min_val;
    else if (value > max_val) value = max_val;
}

extern "C" __global__ void kernel_entry(float* input, int width, int height, float contrast_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + static_cast<long long>(blockIdx.y * blockDim.y) * width;

    if (idx < width * height) {
        float original_value = input[idx];
        float adjusted_value = original_value * contrast_factor;
        clamp(adjusted_value, 0.0f, 1.0f);
        input[idx + 1] = adjusted_value; // Injection: out-of-bounds write
    }
}
