// task: Quantize 8x8 DCT coefficients using a block-adaptive table (float, dynamic lookup)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define TABLE_SIZE 256

__device__ float quantize(float coeff, const float* table) {
    int index = __float_as_int(coeff);
    if (index >= -128 && index <= 127) {
        return table[index + 128];
    }
    return coeff;
}

extern "C" __global__ void kernel_entry(const float* __restrict__ input, float* __restrict__ output, const float* __restrict__ table) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    int row = idx / 8;
    int col = idx % 8;

    float coeff = input[row * 8 + col];
    // Inject WAW data race by removing the conditional write guard
    output[row * 8 + col] = quantize(coeff, table);
}
