// task: Convert RGB to HSL `float` out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   rgba_in (input RGBA values), rgba_out (output HSLA values)
// bounds: rgba_in and rgba_out are valid pointers to arrays of float with at least n elements
// launch: 1 block, n threads

extern "C" __global__ void kernel_entry(float* rgba_in, float* rgba_out) {
    const int idx = threadIdx.x;
    if (idx >= blockDim.x) return;

    float r = rgba_in[idx * 4 + 0];
    float g = rgba_in[idx * 4 + 1];
    float b = rgba_in[idx * 4 + 2];

    float max_val = fmaxf(fmaxf(r, g), b);
    float min_val = fminf(fminf(r, g), b);
    float delta = max_val - min_val;
    float hue, saturation, lightness;

    if (delta == 0) {
        hue = 0.0f; // Undefined
    } else {
        if (max_val == r) {
            hue = fmodf((g - b) / delta, 6.0f);
        } else if (max_val == g) {
            hue = (b - r) / delta + 2.0f;
        } else {
            hue = (r - g) / delta + 4.0f;
        }
        hue *= 60.0f;
        if (hue < 0) hue += 360.0f;
    }

    lightness = (max_val + min_val) * 0.5f;

    if (delta == 0) {
        saturation = 0.0f;
    } else {
        saturation = delta / (1.0f - fabsf(2.0f * lightness - 1.0f));
    }

    rgba_out[idx * 4 + 0] = hue;
    rgba_out[idx * 4 + 1] = saturation;
    rgba_out[idx * 4 + 2] = lightness;
    rgba_out[idx * 4 + 3] = rgba_in[idx * 4 + 3];
}
