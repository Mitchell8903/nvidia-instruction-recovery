// task: Perform 2D IDWT level 1 on `float` blocks and extract watermark from HH sub-band.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* inputData: input block data, float* outputData: output block data, float* watermark: extracted watermark, int width: width of block, int height: height of block
// bounds: width and height must be powers of 2 and at least 4
// launch: gridDim.x = (width / blockDim.x) * (height / blockDim.y), blockDim.x = 16, blockDim.y = 16

__device__ float haarInverse(float a, float b) {
    return (a - b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* inputData, float* outputData, float* watermark, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared[16][16];
    shared[threadIdx.y][threadIdx.x] = inputData[y * width + x];

    // Introduce barrier divergence here
    if (threadIdx.x < 8) {
        __syncthreads();
    }

    // Perform horizontal IDWT level 1
    for (int i = 0; i < blockDim.x / 2; ++i) {
        shared[threadIdx.y][threadIdx.x / 2] = haarInverse(shared[threadIdx.y][threadIdx.x], shared[threadIdx.y][threadIdx.x + 1]);
        __syncthreads();
        if (threadIdx.x % 4 == 0) {
            outputData[y * width + x] = shared[threadIdx.y][threadIdx.x];
        }
    }

    // Perform vertical IDWT level 1
    for (int i = 0; i < blockDim.y / 2; ++i) {
        outputData[(y / 2) * width + x] = haarInverse(outputData[y * width + x], outputData[(y / 2 + 1) * width + x]);
    }

    // Extract watermark from HH sub-band
    if (x == width - 2 && y == height - 2) {
        *watermark = outputData[(height - 2) * width + (width - 2)];
    }
}
