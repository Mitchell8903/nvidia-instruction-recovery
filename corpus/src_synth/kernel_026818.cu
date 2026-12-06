// task: Resize 256x256 uint8_t image to 8x8 float using texture fetches and linear interpolation, then perform pixel-wise mean calculation
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float interpolate(float v00, float v01, float v10, float v11, float u, float v) {
    return (1.0f - v) * ((1.0f - u) * v00 + u * v01) + v * ((1.0f - u) * v10 + u * v11);
}

extern "C" __global__ void kernel_entry(const unsigned char* srcImage, float* output) {
    int dstX = blockIdx.x * blockDim.x + threadIdx.x;
    int dstY = blockIdx.y * blockDim.y + threadIdx.y;

    if (dstX >= 8 || dstY >= 8) return;

    float u = static_cast<float>(dstX) / 7.0f;
    float v = static_cast<float>(dstY) / 7.0f;

    int srcWidth = 256;
    int srcHeight = 256;

    float sum = 0.0f;

    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            int srcX = static_cast<int>(u * srcWidth);
            int srcY = static_cast<int>(v * srcHeight);

            float u1 = u * srcWidth - srcX;
            float v1 = v * srcHeight - srcY;

            if (srcX < 0) ++srcX;
            if (srcY < 0) ++srcY;

            int idx00 = srcY * srcWidth + srcX;
            int idx01 = idx00 + 1;
            int idx10 = idx00 + srcWidth;
            int idx11 = idx10 + 1;

            sum += interpolate(
                static_cast<float>(srcImage[idx00]),
                static_cast<float>(srcImage[idx01]),
                static_cast<float>(srcImage[idx10]),
                static_cast<float>(srcImage[idx11]),
                u1, v1
            );
        }
    }

    output[dstY * 8 + dstX] = sum / (8.0f * 8.0f);
}
