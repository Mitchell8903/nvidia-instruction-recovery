// task: Convert RGB to YCbCr 4:4:4 (fixed-point 8-bit, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float rgb_to_y(float r, float g, float b) {
    return 0.2989 * r + 0.5870 * g + 0.1140 * b;
}

__device__ float rgb_to_cb(float r, float g, float b) {
    return -0.1688 * r - 0.3312 * g + 0.5000 * b + 128.0;
}

__device__ float rgb_to_cr(float r, float g, float b) {
    return 0.5000 * r - 0.4187 * g - 0.0813 * b + 128.0;
}

extern "C" __global__ void kernel_entry(char* in_rgb, char* out_ycbcr, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * 3) return;

    int r_idx = idx;
    int g_idx = idx + width * height;
    int b_idx = idx + 2 * width * height;

    float r = static_cast<float>(in_rgb[r_idx]) / 255.0f;
    float g = static_cast<float>(in_rgb[g_idx]) / 255.0f;
    float b = static_cast<float>(in_rgb[b_idx]) / 255.0f;

    __syncthreads(); // Added synchronization barrier

    float y = rgb_to_y(r, g, b);
    float cb = rgb_to_cb(r, g, b);
    float cr = rgb_to_cr(r, g, b);

    out_ycbcr[r_idx] = static_cast<char>(y * 255.0f);
    out_ycbcr[g_idx] = static_cast<char>(cb * 255.0f);
    out_ycbcr[b_idx] = static_cast<char>(cr * 255.0f);
}
