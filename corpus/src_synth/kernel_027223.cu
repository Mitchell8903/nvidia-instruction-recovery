// task: Fused 8x8 Forward DCT and uniform scalar quantization (float to int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *dct_input, int *output, float scale_factor, unsigned char *quant_table
// bounds: dct_input size is multiple of 64 (8x8 blocks), quant_table size is 64
// launch: gridDim.x and blockDim.x must be multiples of 8

__device__ float fast_cos(float x) {
    return cosf(x);
}

extern "C" __global__ void kernel_entry(float *dct_input, int *output, float scale_factor, unsigned char *quant_table) {
    const int block_id = blockIdx.y * gridDim.x + blockIdx.x;
    const int block_offset = block_id * 64;
    const int thread_id = threadIdx.y * blockDim.x + threadIdx.x;

    __shared__ float shared_dct[64];
    if (thread_id < 64) {
        shared_dct[thread_id] = dct_input[block_offset + thread_id];
    }
    __syncthreads();

    // Fused DCT and Quantization
    int quantized_result = 0;
    for (int k = 0; k < 8; ++k) {
        float sum = 0.0f;
        for (int n = 0; n < 8; ++n) {
            sum += shared_dct[n * 8 + k] * fast_cos((2 * threadIdx.x + 1) * n * M_PI / 16);
        }
        sum *= scale_factor * sqrt(2.0f / 8);
        quantized_result = __float2int_rn(sum);
        quantized_result += quant_table[k];
        if (quantized_result < 0) {
            quantized_result = 0;
        } else if (quantized_result > 255) {
            quantized_result = 255;
        }
        output[block_offset + thread_id] = quantized_result;
    }
}
