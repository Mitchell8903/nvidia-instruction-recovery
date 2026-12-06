// task: Convert RGB to HSV for float image
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float3 rgb_to_hsv(float r, float g, float b) {
    float maxc = fmaxf(fmaxf(r, g), b);
    float minc = fminf(fminf(r, g), b);
    float delta = maxc - minc;
    float h = 0.0f;

    if (delta == 0.0f) {
        h = 0.0f;
    } else if (maxc == r) {
        h = fmodf((g - b) / delta, 6.0f);
    } else if (maxc == g) {
        h = ((b - r) / delta) + 2.0f;
    } else if (maxc == b) {
        h = ((r - g) / delta) + 4.0f;
    }

    h = fmodf(h, 6.0f);
    float s = (maxc == 0.0f) ? 0.0f : (delta / maxc);
    float v = maxc;

    return make_float3(h, s, v);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        long long offset = idx + idy * width;
        float r = input[offset * 3 + 0];
        float g = input[offset * 3 + 1];
        float b = input[offset * 3 + 2];

        float3 hsv = rgb_to_hsv(r, g, b);
        output[offset * 3 + 0] = hsv.x;
        output[offset * 3 + 1] = hsv.y;
        output[offset * 3 + 2] = hsv.z; // Out-of-bounds write
    }
}
