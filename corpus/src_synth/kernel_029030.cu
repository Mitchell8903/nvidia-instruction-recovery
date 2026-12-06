// task: Convert RGB color to HSV for each point (uchar3 to float3)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input image data as uchar4 array, out: output image data as float4 array
// bounds: assume no padding, width and height are multiples of blockDim.x and blockDim.y respectively
// launch: 1D grid with blockDim.x * blockDim.y threads per block

__device__ float rgb_to_hsv(float r, float g, float b) {
    float max_c = fmaxf(fmaxf(r, g), b);
    float min_c = fminf(fminf(r, g), b);
    float delta = max_c - min_c;
    float h, s, v;

    v = max_c;

    if (delta == 0) {
        h = 0;
        s = 0;
    } else {
        s = delta / max_c;
        if (max_c == r) {
            h = fmodf((g - b) / delta, 6);
        } else if (max_c == g) {
            h = ((b - r) / delta) + 2;
        } else {
            h = ((r - g) / delta) + 4;
        }
    }

    return h * 60.0f;
}

extern "C" __global__ void kernel_entry(uchar4* in, float4* out, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    uchar4 pixel = in[y * width + x];
    float r = static_cast<float>(pixel.x) / 255.0f;
    float g = static_cast<float>(pixel.y) / 255.0f;
    float b = static_cast<float>(pixel.z) / 255.0f;

    float h = rgb_to_hsv(r, g, b);
    out[y * width + x] = make_float4(h, r, g, b);
}
