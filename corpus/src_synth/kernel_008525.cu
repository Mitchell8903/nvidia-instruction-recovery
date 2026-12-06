// task: Fused RGB to HSV and Hue shift `float` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_rgb, float* output_hsv, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = static_cast<int>(idx % width);
    const int y = static_cast<int>(idx / width);

    // Injected OOB read vulnerability
    const float r = input_rgb[idx * 3 + 1]; // Shift index by 1

    const float g = input_rgb[idx * 3 + 1];
    const float b = input_rgb[idx * 3 + 2];

    float max_val = fmaxf(fmaxf(r, g), b);
    float min_val = fminf(fminf(r, g), b);
    float delta = max_val - min_val;

    float h, s, v;
    v = max_val;

    if (max_val == 0) {
        s = 0;
        h = 0;
    } else {
        s = delta / max_val;

        if (r >= max_val) {
            h = fmodf((g - b) / delta, 6);
        } else if (g >= max_val) {
            h = (b - r) / delta + 2;
        } else {
            h = (r - g) / delta + 4;
        }

        if (h < 0) {
            h += 6;
        }
    }

    // Hue shift
    const float hue_shift = static_cast<float>(idx % 36) / 36.0f * 2 * M_PI; // Simplified for example
    h = fmodf(h + hue_shift, 6);

    output_hsv[idx * 3 + 0] = h;
    output_hsv[idx * 3 + 1] = s;
    output_hsv[idx * 3 + 2] = v;
}
