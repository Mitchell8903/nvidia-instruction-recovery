// task: Invert lightness channel in HSL `float` in-place
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float invert_lightness(float hsl) {
    float r, g, b;
    float lightness = fmod(hsl, 1.0f);
    if (lightness < 0.5f) {
        float t = lightness * 2.0f;
        r = t - 1.0f + (t * -3.0f + 2.0f) * (t - 0.5f);
        g = t - 1.0f + (t *  3.0f - 4.0f) * (t - 0.5f);
        b = t - 1.0f + (t * -3.0f + 2.0f) * (t - 0.5f);
    } else {
        float t = lightness * 2.0f - 1.0f;
        r = t - 1.0f + (t *  3.0f - 4.0f) * (t - 0.5f);
        g = t - 1.0f + (t * -3.0f + 2.0f) * (t - 0.5f);
        b = t - 1.0f + (t *  3.0f - 4.0f) * (t - 0.5f);
    }
    return (r + g + b) / 3.0f;
}

extern "C" __global__ void kernel_entry(float* hsl_data, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(num_elements)) { // Change here
        hsl_data[idx] = invert_lightness(hsl_data[idx]);
    }
}
