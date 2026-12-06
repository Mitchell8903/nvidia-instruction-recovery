// task: Binarize 8x8 float grid based on per-block mean for a batch of images
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= width * height) return;

    __shared__ float block_sum[64];
    float sum = 0.0f;

    for (int i = 0; i < 8; ++i) {
        int row_idx = idx + i * width;
        for (int j = 0; j < 8; ++j) {
            sum += input[row_idx + j];
        }
    }

    block_sum[threadIdx.x] = sum;

    if (threadIdx.x == 0) {
        float mean = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            mean += block_sum[i];
        }
        mean /= blockDim.x * 64;

        __syncthreads(); // Missing synchronization barrier here

        for (int i = 0; i < 8; ++i) {
            int row_idx = idx + i * width;
            for (int j = 0; j < 8; ++j) {
                output[row_idx + j] = input[row_idx + j] > mean ? 1.0f : 0.0f;
            }
        }
    }
}
