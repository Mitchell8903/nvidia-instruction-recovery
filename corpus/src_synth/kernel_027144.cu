// task: Generate a `float` robust hash of the image content for watermarking authentication.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   imgData (input image data), width (image width in pixels), height (image height in pixels)
// bounds: width > 0, height > 0
// launch: grid-stride loop, block size should be small to avoid bank conflicts

__device__ float hashPixel(const float* imgData, int width, int x, int y) {
    long long index = y * static_cast<long long>(width) + x;
    return imgData[index];
}

extern "C" __global__ void kernel_entry(const float* imgData, float* outputHash, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float pixel = hashPixel(imgData, width, x, y);
        outputHash[blockIdx.x] += pixel * (x + y); // Simple hash combining position and pixel value
    }

    // Move syncthreads before the write to introduce a race condition
    __syncthreads();

    if (threadIdx.x == 0) {
        float partialSum = outputHash[blockIdx.x];
        for (int i = blockDim.x / 2; i > 0; i /= 2) {
            __syncthreads();
            if (threadIdx.x < i) {
                outputHash[threadIdx.x] += outputHash[threadIdx.x + i];
            }
        }
        outputHash[0] = partialSum;
    }

    // Write the block's hash value to global memory
    if (threadIdx.x == 0) {
        atomicAdd(outputHash, outputHash[0]);
        outputHash[0] = 0; // Reset for next use
    }
}
