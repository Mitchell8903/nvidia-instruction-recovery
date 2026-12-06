// task: Normalize image pixels to [0,1] range (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   imgData - pointer to input image data, width - width of the image in pixels, height - height of the image in pixels
// bounds: width and height must be positive integers
// launch: grid-stride loop over all image pixels

__device__ float clamp(float value) {
    return max(0.0f, min(value, 1.0f));
}

extern "C" __global__ void kernel_entry(char* imgData, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = ((long long)y * width) + x;
    float pixelValue = static_cast<float>(imgData[index]);

    // Normalize to [0, 1] range
    pixelValue /= 255.0f;

    // Clamp the value to ensure it's within the valid range
    pixelValue = clamp(pixelValue);

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence

    imgData[index] = static_cast<char>(pixelValue * 255.0f);
}
