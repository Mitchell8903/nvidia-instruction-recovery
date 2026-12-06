// task: Resize image using bilinear interpolation for consistent mask sizes
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   srcImage: input image data, dstImage: output image data, srcWidth: width of input image, srcHeight: height of input image, dstWidth: width of output image, dstHeight: height of output image
// bounds: srcWidth and srcHeight must be positive, dstWidth and dstHeight must be positive
// launch: grid-stride loop over destination pixels

extern "C" __global__ void kernel_entry(const char* srcImage, char* dstImage, int srcWidth, int srcHeight, int dstWidth, int dstHeight) {
    int dstX = blockIdx.x * blockDim.x + threadIdx.x;
    int dstY = blockIdx.y * blockDim.y + threadIdx.y;

    if (dstX >= dstWidth || dstY >= dstHeight) return;

    float u = static_cast<float>(dstX) / (dstWidth - 1);
    float v = static_cast<float>(dstY) / (dstHeight - 1);

    int srcXL = static_cast<int>(u * (srcWidth - 1));
    int srcXR = min(srcXL + 1, srcWidth - 1);
    int srcYL = static_cast<int>(v * (srcHeight - 1));
    int srcYR = min(srcYL + 1, srcHeight - 1);

    float wL = u * (srcWidth - 1) - srcXL;
    float wR = 1.0f - wL;
    float wT = v * (srcHeight - 1) - srcYL;
    float wB = 1.0f - wT;

    char* srcPtrTL = const_cast<char*>(srcImage + (srcYL * srcWidth + srcXL));
    char* srcPtrTR = const_cast<char*>(srcImage + (srcYL * srcWidth + srcXR));
    char* srcPtrBL = const_cast<char*>(srcImage + ((srcYR * srcWidth) + srcXL));
    char* srcPtrBR = const_cast<char*>(srcImage + ((srcYR * srcWidth) + srcXR));

    // Remove the synchronization barrier
    __syncthreads();

    char interpolatedValue = static_cast<char>(
        wT * (wL * (*srcPtrTL) + wR * (*srcPtrTR)) +
        wB * (wL * (*srcPtrBL) + wR * (*srcPtrBR))
    );

    dstImage[(dstY * dstWidth + dstX)] = interpolatedValue;
}
