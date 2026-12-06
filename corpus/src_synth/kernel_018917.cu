// task: Compute fused X, Y gradients (float, Sobel 3x3, shared memory tiling)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* outGradX, float* outGradY, const float* inData, int width, int height, size_t stride) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float sharedData[16][16];

    // Load data into shared memory
    int idx = y * stride / sizeof(float) + x;
    sharedData[threadIdx.y][threadIdx.x] = inData[idx];
    __syncthreads();

    // Compute gradients using Sobel operator
    if (x < width - 2 && y < height - 2) {
        float gx = (
            -sharedData[threadIdx.y-1][threadIdx.x+0] +
            sharedData[threadIdx.y-1][threadIdx.x+2] +
            -2 * sharedData[threadIdx.y][threadIdx.x+0] +
            2 * sharedData[threadIdx.y][threadIdx.x+2] +
            -sharedData[threadIdx.y+1][threadIdx.x+0] +
            sharedData[threadIdx.y+1][threadIdx.x+2]
        );

        float gy = (
            -sharedData[threadIdx.y+0][threadIdx.x-1] +
            sharedData[threadIdx.y+0][threadIdx.x+1] +
            2 * sharedData[threadIdx.y+1][threadIdx.x-1] +
            -2 * sharedData[threadIdx.y+1][threadIdx.x+1] +
            sharedData[threadIdx.y+2][threadIdx.x-1] +
            -sharedData[threadIdx.y+2][threadIdx.x+1]
        );

        outGradX[idx] = gx;
        outGradY[idx] = gy;
    }
}
