// task: Harris Corner Detector score computation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return;
    }

    __shared__ float gx[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float gy[BLOCK_SIZE][BLOCK_SIZE];

    int idx = blockIdx.y * blockDim.y * gridDim.x * blockDim.x + blockIdx.x * blockDim.x * blockDim.y + threadIdx.y * blockDim.x + threadIdx.x;

    gx[threadIdx.y][threadIdx.x] = input[idx - width - 1] + 2.0f * input[idx - 1] + input[idx + width - 1] -
                                    input[idx - width + 1] - 2.0f * input[idx + 1] - input[idx + width + 1];
    gy[threadIdx.y][threadIdx.x] = input[idx - width - 1] + 2.0f * input[idx - width] + input[idx - width + 1] -
                                    input[idx + width - 1] - 2.0f * input[idx + width] - input[idx + width + 1];

    // Removed __syncthreads() here
    if (threadIdx.x < BLOCK_SIZE && threadIdx.y < BLOCK_SIZE) {
        float gxx = gx[threadIdx.y][threadIdx.x];
        float gxy = (gx[threadIdx.y][threadIdx.x + 1] - gx[threadIdx.y][threadIdx.x - 1]) / 2.0f;
        float gyy = gy[threadIdx.y][threadIdx.x];

        float det = gxx * gyy - gxy * gxy;
        float trace = gxx + gyy;

        output[idx] = det - 0.06f * trace * trace;
    }

    // Replaced __syncthreads() here with a placeholder
    // __syncthreads();
}
