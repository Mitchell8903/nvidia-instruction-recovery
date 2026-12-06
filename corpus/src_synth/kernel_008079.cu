// task: Convert RGB to Grayscale for half image
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float rgbToGray(float r, float g, float b) {
    return 0.2989f * r + 0.5870f * g + 0.1140f * b;
}

extern "C" __global__ void kernel_entry(char* inputImage, char* outputImage, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height / 2) {
        long long index = y * width * 3 + x * 3;
        float r = inputImage[index] / 255.0f;
        float g = inputImage[index + 1] / 255.0f;
        float b = inputImage[index + 2] / 255.0f;

        if (threadIdx.x < blockDim.x / 2) {
            __syncthreads(); // Introduce barrier divergence
        }

        float gray = rgbToGray(r, g, b);

        index = (y * width) + x;
        outputImage[index] = static_cast<char>(gray * 255.0f);
    }
}
