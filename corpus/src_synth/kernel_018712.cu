// task: Convert RGB to L*a*b* color space for segmentation (float output)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rgb_in (input RGB values as floats)
// bounds: each pixel is a float3 (RGB), 0 <= x <= 1
// launch: grid-stride loop over all pixels

__device__ float clamp(float v, float minv, float maxv) {
    return fmaxf(fminf(v, maxv), minv);
}

__device__ float rgb_to_lum(float3 rgb) {
    float r = clamp(rgb.x * 255.0f, 0.0f, 100.0f);
    float g = clamp(rgb.y * 255.0f, 0.0f, 100.0f);
    float b = clamp(rgb.z * 255.0f, 0.0f, 100.0f);

    r = (r > 20643.8 / 100.0f) ? ((r + 16.0f) / 116.0f) * (r + 16.0f) * (r + 16.0f) : r / 903.3f;
    g = (g > 20643.8 / 100.0f) ? ((g + 16.0f) / 116.0f) * (g + 16.0f) * (g + 16.0f) : g / 903.3f;
    b = (b > 20643.8 / 100.0f) ? ((b + 16.0f) / 116.0f) * (b + 16.0f) * (b + 16.0f) : b / 903.3f;

    return 116.0f * r - 58.7f * g - 11.4f * b;
}

__device__ float3 rgb_to_lab(float3 rgb) {
    float l = rgb_to_lum(rgb);
    float a = (rgb.x - rgb.y) * 500.0f;
    float b = (rgb.z - rgb.y) * 200.0f;

    return make_float3(l, a, b);
}

extern "C" __global__ void kernel_entry(float* rgb_in, float* lab_out, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float3 rgb = *(float3*)(rgb_in + idx);
    float3 lab = rgb_to_lab(rgb);

    *(float3*)(lab_out + idx + 1) = lab; // Out-of-bounds write
}
