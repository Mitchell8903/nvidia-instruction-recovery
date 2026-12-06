// task: Post-stack time migration, 2D, finite difference operator, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inData: input data array
// bounds: inData is allocated with size (gridDim.x * blockDim.x) x (gridDim.y * blockDim.y)
// launch: gridDim and blockDim must be 1D, with gridDim.x = blockDim.x and gridDim.y = blockDim.y

__device__ float computeStencil(float* inData, int width, int height, int x, int y) {
    float sum = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (x + dx >= 0 && x + dx < width && y + dy >= 0 && y + dy < height) {
                sum += inData[(y + dy) * width + (x + dx)];
            }
        }
    }
    return sum / 9.0f;
}

extern "C" __global__ void kernel_entry(float* outData, float* inData, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __syncthreads(); // Missing barrier
    outData[y * width + x] = computeStencil(inData, width, height, x, y);
}
