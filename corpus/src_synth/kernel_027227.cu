// task: Batched 8x8 Forward DCT on multiple image blocks (float, global memory)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int block_size = 8;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float dct[64];
    for (int k = 0; k < block_size; ++k) {
        for (int l = 0; l < block_size; ++l) {
            float sum = 0.0f;
            for (int i = 0; i < block_size; ++i) {
                for (int j = 0; j < block_size; ++j) {
                    const int ii = y * width + x * block_size + i;
                    const int jj = y * width + x * block_size + j;
                    sum += input[ii] * cosf((2.0f * i + 1.0f) * k * M_PI / (2.0f * block_size)) *
                           cosf((2.0f * j + 1.0f) * l * M_PI / (2.0f * block_size));
                }
            }
            dct[k * block_size + l] = sum;
        }
    }

    for (int k = 0; k < block_size; ++k) {
        for (int l = 0; l < block_size; ++l) {
            const int ii = y * width + x * block_size + k;
            const int jj = y * width + x * block_size + l;
            output[ii] = dct[k * block_size + l];
        }
    }
}
