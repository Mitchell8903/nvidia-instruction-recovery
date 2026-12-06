// task: Compute image gradient magnitude (half, using L2 norm, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inputImage: Input image data (shared memory), width: Width of the image, height: Height of the image, outputGradient: Output gradient magnitude data
// bounds: width > 0, height > 0, inputImage has at least 2 pixels in each dimension
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* __restrict__ inputImage, float* __restrict__ outputGradient, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float gx = inputImage[y * width + x + 1] - inputImage[y * width + x - 1];
        float gy = inputImage[(y + 1) * width + x] - inputImage[(y - 1) * width + x];

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        float magnitude = sqrtf(gx * gx + gy * gy);
        outputGradient[y * width + x] = magnitude;
    }
}
