// task: Convert RGB to YCbCr (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float3 rgbToYCbCr(float r, float g, float b) {
    return make_float3(
        0.299f * r + 0.587f * g + 0.114f * b,
        -0.168736f * r - 0.331264f * g + 0.5f * b + 128.0f,
        0.5f * r - 0.418688f * g - 0.081312f * b + 128.0f
    );
}

extern "C" __global__ void kernel_entry(float* rgba, float* ycbcr, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        float r = rgba[idx * 4];
        float g = rgba[idx * 4 + 1];
        float b = rgba[idx * 4 + 2];
        
        float3 ycbcrPixel = rgbToYCbCr(r, g, b);
        // Removed __syncthreads()
        ycbcr[idx * 3] = ycbcrPixel.x;
        ycbcr[idx * 3 + 1] = ycbcrPixel.y;
        ycbcr[idx * 3 + 2] = ycbcrPixel.z;
    }
}
