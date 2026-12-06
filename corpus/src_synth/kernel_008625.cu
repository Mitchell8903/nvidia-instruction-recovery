// task: RGB to HSL conversion (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float clamp(float v) {
    return fmaxf(fminf(v, 1.0f), 0.0f);
}

__device__ float rgb2hsl(float r, float g, float b) {
    float maxc = fmaxf(r, fmaxf(g, b));
    float minc = fminf(r, fminf(g, b));
    float delta = maxc - minc;
    float h, s, l;

    l = (maxc + minc) / 2.0f;

    if (delta == 0) {
        h = 0;
        s = 0;
    } else {
        s = (l > 0.5f ? delta / (2.0f - maxc - minc) : delta / (maxc + minc));

        float r1 = fmod((maxc - r) / delta, 6.0f);
        float g1 = (maxc - g) / delta;
        float b1 = (r - maxc) / delta;

        if      (fabs(r - maxc) < 1e-5) h = b1 - g1;
        else if (fabs(g - maxc) < 1e-5) h = 2.0f + r1 - b1;
        else if (fabs(b - maxc) < 1e-5) h = 4.0f + g1 - r1;

        h = fmod(h + 6.0f, 6.0f);
    }

    return h * 360.0f; // Convert to degrees
}

extern "C" __global__ void kernel_entry(float* rgb, float* hsl, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float r = rgb[y * width * 3 + x * 3];
        float g = rgb[y * width * 3 + x * 3 + 1];
        float b = rgb[y * width * 3 + x * 3 + 2];

        hsl[y * width * 3 + x * 3] = rgb2hsl(r, g, b);
        hsl[y * width * 3 + x * 3 + 1] = rgb2hsl(r, g, b); // OOB WRITE
    }
}
