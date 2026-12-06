// task: Dequantize 8x8 block of coefficients using pre-computed log-quantization table (int to float, constant memory table)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float dequantize(int coeff, const float* quant_table) {
    return coeff * quant_table[coeff & 255];
}

extern "C" __global__ void kernel_entry(float* output, const int* input, const float* quant_table) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < 8 && col < 8) {
        long long idx = row * 8 + col;
        output[idx] = dequantize(input[idx], quant_table); // Non-atomic write
    }
}
