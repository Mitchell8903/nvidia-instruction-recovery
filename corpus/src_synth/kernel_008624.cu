// task: HSL to RGB conversion (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float clamp(float value, float min, float max) {
    return fmaxf(fminf(value, max), min);
}

__device__ void hslToRgb(float h, float s, float l, float &r, float &g, float &b) {
    if (s == 0.0f) {
        r = g = b = l;
        return;
    }

    float q = l < 0.5f ? l * (1 + s) : l + s - l * s;
    float p = 2 * l - q;

    auto hueToRgb = [&](float h) -> float {
        if (h < 0.0f) h += 1.0f;
        else if (h > 1.0f) h -= 1.0f;
        if (h < 1.0f / 6.0f) return p + (q - p) * 6 * h;
        if (h < 1.0f / 2.0f) return q;
        if (h < 2.0f / 3.0f) return p + (q - p) * (2.0f / 3.0f - h) * 6;
        return p;
    };

    r = hueToRgb(h + 1.0f / 3.0f);
    g = hueToRgb(h);
    b = hueToRgb(h - 1.0f / 3.0f);
}

extern "C" __global__ void kernel_entry(float *hsl, float *rgb, int numElements) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    float h = hsl[idx * 3];
    float s = hsl[idx * 3 + 1];
    float l = hsl[idx * 3 + 2];

    float r, g, b;
    hslToRgb(h, s, l, r, g, b);

    if (threadIdx.x % 2 == 0) __syncthreads(); // Introduce barrier divergence

    rgb[idx * 3] = clamp(r, 0.0f, 1.0f);
    rgb[idx * 3 + 1] = clamp(g, 0.0f, 1.0f);
    rgb[idx * 3 + 2] = clamp(b, 0.0f, 1.0f);
}
