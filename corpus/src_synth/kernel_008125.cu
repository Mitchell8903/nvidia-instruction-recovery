// task: Convert RGB to CMYK for float image
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float clamp(float v, float min, float max) {
    return fmaxf(fminf(v, max), min);
}

__device__ void rgb_to_cmyk(float r, float g, float b, float &c, float &m, float &y, float &k) {
    c = 1.0f - clamp(r, 0.0f, 1.0f);
    m = 1.0f - clamp(g, 0.0f, 1.0f);
    y = 1.0f - clamp(b, 0.0f, 1.0f);

    float min_cmy = fminf(fminf(c, m), y);
    k = fmaxf(0.0f, min_cmy);

    if (k != 1.0f) {
        c = (c - k) / (1.0f - k);
        m = (m - k) / (1.0f - k);
        y = (y - k) / (1.0f - k);
    } else {
        c = 0.0f;
        m = 0.0f;
        y = 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float *rgb, float *cmyk, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (blockIdx.y * blockDim.y + threadIdx.y) * width;
    if (idx < width * height) {
        float r = rgb[idx * 3];
        float g = rgb[idx * 3 + 1];
        float b = rgb[idx * 3 + 2];

        float c, m, y, k;
        rgb_to_cmyk(r, g, b, c, m, y, k);

        cmyk[idx * 4] = c;          // Original line
        cmyk[idx * 4 + 1] = m;      // Original line
        cmyk[idx * 4 + 2] = y;      // Original line
        cmyk[idx * 4 + 3] = k;      // Original line (commented out to introduce OOB write)
    }
}
