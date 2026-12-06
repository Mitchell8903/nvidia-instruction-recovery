// task: Nearest neighbor 2D image resizing with atomic accumulation (sparse output)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputImage: Input 2D image data as a char pointer
//         outputImage: Output 2D image data as a float pointer
//         widthIn: Width of the input image
//         heightIn: Height of the input image
//         widthOut: Desired width of the output image
//         heightOut: Desired height of the output image
// bounds: widthIn, heightIn, widthOut, heightOut are positive integers
// launch: gridDim.x * blockDim.x should be at least widthOut, and gridDim.y * blockDim.y should be at least heightOut

extern "C" __global__ void kernel_entry(const char* inputImage, float* outputImage, int widthIn, int heightIn, int widthOut, int heightOut) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= widthOut || y >= heightOut) {
        return;
    }

    float scaleWidth = static_cast<float>(widthIn - 1) / (widthOut - 1);
    float scaleHeight = static_cast<float>(heightIn - 1) / (heightOut - 1);

    long long xSrc = static_cast<long long>(x * scaleWidth);
    long long ySrc = static_cast<long long>(y * scaleHeight);

    float dx = x * scaleWidth - xSrc;
    float dy = y * scaleHeight - ySrc;

    const char* rowIn = inputImage + ySrc * widthIn;
    float value1 = rowIn[xSrc];
    float value2 = rowIn[min(xSrc + 1, static_cast<long long>(widthIn - 1))];

    __syncthreads();

    outputImage[y * widthOut + x] += (1.0f - dx) * (1.0f - dy) * value1; // Plain non-atomic write
    outputImage[y * widthOut + x] = dx * (1.0f - dy) * value2; // Removed if guard, plain non-atomic write

    __syncthreads();
}
