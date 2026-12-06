// task: SAD cost for float images (7x7 window, texture memory lookup)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   imgA: pointer to the first image in float format
// bounds: width and height are multiples of 8
// launch: gridDim.x = (width + 7) / 8, gridDim.y = (height + 7) / 8; blockDim.x = blockDim.y = 8
extern "C" __global__ void kernel_entry(float* imgA, float* imgB, int width, int height, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float sharedA[8][7];
    __shared__ float sharedB[8][7];

    for (int i = 0; i < 8; ++i) {
        if (x + i <= width && y < height) { // Injection: change '<' to '<='
            sharedA[threadIdx.x][i] = imgA[(y * width + x + i)];
        } else {
            sharedA[threadIdx.x][i] = 0.0f;
        }
        __syncthreads();
    }

    for (int j = 0; j < 8; ++j) {
        if (x < width && y + j <= height) { // Injection: change '<' to '<='
            sharedB[j][threadIdx.y] = imgB[(y * width + x)];
        } else {
            sharedB[j][threadIdx.y] = 0.0f;
        }
        __syncthreads();
    }

    float sad = 0.0f;
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            sad += fabs(sharedA[threadIdx.x + i][threadIdx.y + j] - sharedB[i][j]);
        }
    }

    output[(y * width + x)] = sad;
}
