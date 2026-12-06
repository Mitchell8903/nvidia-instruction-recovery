// task: Resize 128x128 uint8_t image to 8x8 float using texture fetches and nearest neighbor, then compute mode pixel value
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   srcImage: input image data, dstImage: output image data, modePixel: mode pixel value
// bounds: srcImage is 128x128 uint8_t, dstImage is 8x8 float, modePixel is float
// launch: 8x8 grid, 16x16 block

extern "C" __global__ void kernel_entry(const unsigned char* srcImage, float* dstImage, float modePixel) {
    const int dstX = blockIdx.x * blockDim.x + threadIdx.x;
    const int dstY = blockIdx.y * blockDim.y + threadIdx.y;

    if (dstX >= 8 || dstY >= 8) return;

    const int srcWidth = 128;
    const int srcHeight = 128;
    const float scale = 16.0f;

    const int srcX = __float2int_rn(dstX * scale);
    const int srcY = __float2int_rn(dstY * scale);

    if (srcX >= srcWidth || srcY >= srcHeight) return;

    const int srcIdx = srcY * srcWidth + srcX;
    const unsigned char srcValue = srcImage[srcIdx];

    float dstValue = static_cast<float>(srcValue);
    dstValue /= 255.0f; // Normalize to [0, 1]

    // WAW data race vulnerability
    dstImage[dstY * 8 + dstX] = dstValue;

    __syncthreads();
}
