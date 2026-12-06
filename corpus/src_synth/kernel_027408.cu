// task: Fused JPEG 8x8 Dequantization and IDCT (short to float, for Cr plane)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: short * - input quantized values, output: float * - output dequantized values, qtable: short * - quantization table
// bounds: input and output arrays have size 64 (8x8), qtable is 64 elements long
// launch: grid of at least 1 block with 64 threads

__device__ float fast_inv_sqrt(float number) {
    float x2, y;
    const float threehalfs = 1.5F;

    x2 = number * 0.5F;
    y  = number;
    y  = __frsqrt_rn(y);
    y  = y * (threehalfs - (x2 * y * y));
    return y;
}

__device__ float fast_sqrt(float number) {
    return 1.0f / fast_inv_sqrt(number);
}

extern "C" __global__ void kernel_entry(short *input, float *output, short *qtable) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 64) return;

    float dequantized_value = input[idx] * fast_sqrt(qtable[idx]); // Race here
    output[idx] = dequantized_value;
}
