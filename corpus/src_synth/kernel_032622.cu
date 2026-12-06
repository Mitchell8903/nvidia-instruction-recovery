// task: Image pixel value range mapping (int16, linear scaling)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   srcPixels: input image pixels as int16_t*
//         destPixels: output image pixels as int16_t*
//         width: image width as int
//         height: image height as int
// bounds: width and height are non-negative, srcPixels and destPixels point to valid memory
// launch: grid-stride loop, block size 256 threads per block

extern "C" __global__ void kernel_entry(int16_t* srcPixels, int16_t* destPixels, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int16_t minVal = 0; // Minimum input pixel value
    const int16_t maxVal = 32767; // Maximum input pixel value
    const int16_t newMinVal = 0; // Desired minimum output pixel value
    const int16_t newMaxVal = 32767; // Desired maximum output pixel value

    if (idx < width * height) {
        const int16_t srcPixel = srcPixels[idx];
        float scaledValue;
        if (threadIdx.x % 2 == 0) { // Divergent branch
            scaledValue = ((srcPixel - minVal) / static_cast<float>(maxVal - minVal)) * (newMaxVal - newMinVal) + newMinVal;
        } else {
            scaledValue = srcPixel; // Different operation for divergence
        }
        destPixels[idx] = static_cast<int16_t>(scaledValue);
    }
}
