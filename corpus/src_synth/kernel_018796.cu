// task: Convert HSV to RGB after hue-based mask application (`float` input)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   hues (input): float array of HSV hues [0, 1], masks (input): float array of binary masks [0, 1], rgb (output): float array of RGB values [0, 1]
// bounds: hues and masks have the same size, rgb has three times the size of hues
// launch: grid-stride loop over hues

__device__ float3 hsv_to_rgb(float h, float s, float v) {
    int i = floor(h * 6);
    float f = h * 6 - i;
    float p = v * (1 - s);
    float q = v * (1 - f * s);
    float t = v * (1 - (1 - f) * s);

    if (i == 0) return make_float3(v, t, p);
    if (i == 1) return make_float3(q, v, p);
    if (i == 2) return make_float3(p, v, t);
    if (i == 3) return make_float3(p, q, v);
    if (i == 4) return make_float3(t, p, v);
    if (i == 5) return make_float3(v, p, q);

    return make_float3(0, 0, 0); // invalid hue
}

extern "C" __global__ void kernel_entry(float* hues, float* masks, float* rgb, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) return;

    float h = hues[idx];
    float m = masks[idx];

    if (m == 0) {
        rgb[idx * 3] = 0;
        rgb[idx * 3 + 1] = 0;
        rgb[idx * 3 + 2] = 0;
    } else {
        float s = h; // Assuming saturation is equal to hue for simplicity
        float v = h; // Assuming value is equal to hue for simplicity

        float3 rgb_val = hsv_to_rgb(h, s, v);
        rgb[idx * 3 + 1] = rgb_val.x; // Out-of-bounds write: shift index by +1
    }
}
