// task: Convert HSL to RGB `float` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   hsl: pointer to input HSL values (char[3*n]), rgb: pointer to output RGB values (char[3*n])
// bounds: n > 0, hsl[i] is in [0, 255], s[i] is in [0, 100], l[i] is in [0, 100]
// launch: grid-stride loop over n, block size (1, 1, 1)
extern "C" __global__ void kernel_entry(char* hsl, char* rgb, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float h = static_cast<float>(hsl[i * 3] / 255.0f);
    float s = static_cast<float>(hsl[i * 3 + 1] / 100.0f);
    float l = static_cast<float>(hsl[i * 3 + 2] / 100.0f);

    if (s == 0) {
        // Removed atomicAdd, replaced with a plain write
        rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = static_cast<char>(l * 255);
    } else {
        float q = l < 0.5f ? l * (1 + s) : l + s - l * s;
        float p = 2 * l - q;

        auto f = [&](float p, float q, float t) -> float {
            if (t < 0) t += 1;
            if (t > 1) t -= 1;
            if (t < 1.0f / 6) return p + (q - p) * 6 * t;
            if (t < 1.0f / 2) return q;
            if (t < 2.0f / 3) return p + (q - p) * (2.0f / 3 - t) * 6;
            return p;
        };

        float r = f(p, q, h + 1.0f / 3);
        float g = f(p, q, h);
        float b = f(p, q, h - 1.0f / 3);

        // Removed atomicExch, replaced with a plain write
        rgb[i * 3] = static_cast<char>(r * 255);
        rgb[i * 3 + 1] = static_cast<char>(g * 255);
        rgb[i * 3 + 2] = static_cast<char>(b * 255);
    }
}
