// task: Calculate block activity for rate control (variance of 8x8 block, float)
// injection_type: raw_data_race

// args:   input: input data array (float*), width: image width (int), height: image height (int)
// bounds: input is at least width*height elements in size
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

#include <cuda_runtime.h>

__device__ float variance(float* block, int blockSize) {
    float sum = 0.0f;
    for (int i = 0; i < blockSize; ++i) {
        sum += block[i];
    }
    float mean = sum / blockSize;

    float var = 0.0f;
    for (int i = 0; i < blockSize; ++i) {
        var += (block[i] - mean) * (block[i] - mean);
    }
    return var / blockSize;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int blockWidth = 8;
    const int blockHeight = 8;

    const int blockIdxX = blockIdx.x * blockDim.x + threadIdx.x;
    const int blockIdxY = blockIdx.y * blockDim.y + threadIdx.y;

    if (blockIdxX >= width || blockIdxY >= height) {
        return;
    }

    __shared__ float sharedBlock[blockWidth * blockHeight];

    for (int i = 0; i < blockWidth && blockIdxX + i < width; ++i) {
        sharedBlock[i] = input[(blockIdxY * width + blockIdxX + i) * height + blockIdxY];
    }

    // Removed __syncthreads()

    float var = variance(sharedBlock, blockWidth);

    output[blockIdxY * (width / blockWidth) + blockIdxX] = var;
}
