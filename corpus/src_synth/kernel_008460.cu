// task: Convert RGB to HSV `float` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   r, g, b - input RGB values as floats, h, s, v - output HSV values as floats
// bounds: 0 <= r, g, b <= 1
// launch: grid-stride loop over pixels

__device__ float min3(float a, float b, float c) {
    return fminf(fminf(a, b), c);
}

__device__ float max3(float a, float b, float c) {
    return fmaxf(fmaxf(a, b), c);
}

extern "C" __global__ void kernel_entry(float* r, float* g, float* b, float* h, float* s, float* v, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int x = idx % width;
    int y = idx / width;

    float R = r[idx];
    float G = g[idx];
    float B = b[idx];

    __syncthreads(); // Remove this to introduce the race

    float min_val = min3(R, G, B);
    float max_val = max3(R, G, B);

    *v = max_val;

    if (max_val == 0) {
        *h = 0;
        *s = 0;
    } else {
        *s = (max_val - min_val) / max_val;

        if (max_val == R) {
            *h = fmodf((G - B) / (max_val - min_val), 6);
        } else if (max_val == G) {
            *h = (B - R) / (max_val - min_val) + 2;
        } else {
            *h = (R - G) / (max_val - min_val) + 4;
        }

        if (*h < 0) {
            *h += 6;
        }
    }

    h[idx] *= 60; // Convert to degrees
}
