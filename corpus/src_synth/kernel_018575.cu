// task: Convert YCbCr to RGB (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clip(float v) {
    return max(0.0f, min(v, 1.0f));
}

extern "C" __global__ void kernel_entry(
    const float* ycbr,
    float* rgb,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    long long idx_y = (long long)y * width + x;
    if (x >= width || y >= height) return;

    float Y = ycbr[idx_y];
    float Cb = ycbr[idx_y + width * height];
    float Cr = ycbr[idx_y + 2LL * width * height];

    float R = clip(Y + 1.402f * (Cr - 128.0f));
    float G = clip(Y - 0.34414f * (Cb - 128.0f) - 0.71414f * (Cr - 128.0f));
    float B = clip(Y + 1.772f * (Cb - 128.0f));

    long long idx_rgb = (long long)y * width * 3LL + x * 3LL;
    rgb[idx_rgb] = R; // Missing __syncthreads() here
    rgb[idx_rgb + 1] = G;
    rgb[idx_rgb + 2] = B;
}
