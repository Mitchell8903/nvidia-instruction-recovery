// task: Downsample YCbCr 4:4:4 to 4:2:0 using nearest neighbor on chroma planes (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   srcY: pointer to input Y plane, srcC: pointer to input CbCr planes, dstY: pointer to output Y plane, dstCb: pointer to output Cb plane, dstCr: pointer to output Cr plane, width: width of the image in pixels, height: height of the image in pixels
// bounds: width must be even; height must be a multiple of 2
// launch: gridDim.x = (width + 1) / 2, blockDim.x = 32; gridDim.y = height / 2, blockDim.y = 8

__device__ int clamp(int value, int minVal, int maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(const char* srcY, const char* srcC, char* dstY, char* dstCb, char* dstCr, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height) return;

    int srcYIdx = (y * 2) * width + x * 2;
    int dstYIdx = y * width + x;

    dstY[dstYIdx] = srcY[srcYIdx];

    int srcCIdx = (y * 4) * width / 2 + (x * 2);
    int dstCbIdx = y * width / 2 + x;
    int dstCrIdx = (y * width / 2 + x) + height / 2;

    dstCb[dstCbIdx] = srcC[srcCIdx];
    dstCr[dstCrIdx] = srcC[srcCIdx + 1];

    if (threadIdx.x < 32) {
        __syncthreads();
    }
}
