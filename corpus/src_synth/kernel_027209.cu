// task: Convert HSV to RGB (float, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

static __device__ float clamp(float v, float min_val, float max_val) {
    return fmaxf(fminf(v, max_val), min_val);
}

static __device__ float hue2rgb(float p, float q, float t) {
    if (t < 0.0f) t += 1.0f;
    if (t > 1.0f) t -= 1.0f;
    if (t < 1.0f / 3.0f) return p + (q - p) * t * 3.0f;
    if (t < 2.0f / 3.0f) return q;
    return p + (q - p) * (2.0f / 3.0f - t) * 3.0f;
}

extern "C" __global__ void kernel_entry(float* hsv, float* rgb, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float h = hsv[idx];
    float s = hsv[idx + width * height];
    float v = hsv[idx + 2 * width * height];

    if (s == 0.0f) {
        rgb[idx] = v;
        rgb[idx + width * height] = v;
        rgb[idx + 2 * width * height] = v;
    } else {
        float r, g, b;
        float q = v * (1 - s);
        float p = v * (1 - s * cosf(2.0f * M_PI * h) / 3.0f);
        float t = v * (1 - s * sinf(2.0f * M_PI * h) / 3.0f);

        if (h < 1.0f / 6.0f && threadIdx.x < 4) {
            r = v;
            g = t;
            b = p;
        } else if (h < 2.0f / 6.0f && threadIdx.x < 3) {
            r = q;
            g = v;
            b = p;
        } else if (h < 3.0f / 6.0f && threadIdx.x < 2) {
            r = p;
            g = v;
            b = t;
        } else if (h < 4.0f / 6.0f && threadIdx.x < 1) {
            r = p;
            g = q;
            b = v;
        } else if (h < 5.0f / 6.0f) {
            r = t;
            g = p;
            b = v;
        } else {
            r = v;
            g = p;
            b = q;
        }

        rgb[idx] = clamp(r, 0.0f, 1.0f);
        rgb[idx + width * height] = clamp(g, 0.0f, 1.0f);
        rgb[idx + 2 * width * height] = clamp(b, 0.0f, 1.0f);
    }
}
