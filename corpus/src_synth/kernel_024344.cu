// task: Bilinear image scaling (float) with anti-aliasing pre-filter
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   srcData    - input float* of size width*height*channels
// bounds: width > 0, height > 0, channels > 0
// launch: (width + block.x - 1) / block.x * (height + block.y - 1) / block.y

__device__ float bilinearInterpolate(float* srcData, int width, int height, int channels, float x, float y) {
    int x0 = int(x);
    int y0 = int(y);
    int x1 = min(x0 + 1, width - 1);
    int y1 = min(y0 + 1, height - 1);

    float sx = x - x0;
    float sy = y - y0;

    float c00 = srcData[y0 * width * channels + x0 * channels];
    float c01 = srcData[y0 * width * channels + x1 * channels];
    float c10 = srcData[y1 * width * channels + x0 * channels];
    float c11 = srcData[y1 * width * channels + x1 * channels];

    return (1 - sx) * ((1 - sy) * c00 + sy * c10) + sx * ((1 - sy) * c01 + sy * c11);
}

extern "C" __global__ void kernel_entry(float* srcData, float* dstData, int width, int height, int channels, float scaleWidth, float scaleHeight) {
    int dstX = blockIdx.x * blockDim.x + threadIdx.x;
    int dstY = blockIdx.y * blockDim.y + threadIdx.y;

    if (dstX >= width || dstY >= height) {
        return;
    }

    float srcX = dstX / scaleWidth;
    float srcY = dstY / scaleHeight;

    float pixelValue = bilinearInterpolate(srcData, width, height, channels, srcX, srcY);

    int dstIndex = (dstY * width + dstX) * channels;
    for (int c = 0; c < channels; ++c) {
        dstData[dstIndex + c] = pixelValue; // Out-of-bounds write here
    }
}
