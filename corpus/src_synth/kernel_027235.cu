// task: Fused 8x8 Inverse Integer DCT and JPEG dequantization (int8, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int32_t dct_quantize(int32_t value, int32_t scale) {
    return (value * scale + 128) >> 8;
}

extern "C" __global__ void kernel_entry(char* input, char* output, int stride, int width, int height, int quant_scale) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int32_t dct_value = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            dct_value += input[(y + i) * stride + x + j] * cosf((2 * threadIdx.x + 1) * i * M_PI / 16) * cosf((2 * threadIdx.y + 1) * j * M_PI / 16);
        }
    }

    dct_value = dct_quantize(dct_value, quant_scale);

    output[y * stride + x] = (char)dct_value; // Removed __syncthreads() here
}
