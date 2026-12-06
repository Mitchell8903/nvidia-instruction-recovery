// task: Inverse quantize 8x8 DCT coefficients (int16 input, scalar de-quantizer)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int16_t *input: input DCT coefficients, size 64 (8x8)
// bounds: none
// launch: grid-stride loop; assume 8 threads per block
extern "C" __global__ void kernel_entry(int16_t *input) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    int16_t coeff = input[idx];
    float de_quantizer = 2.0f; // scalar de-quantizer value

    float result = static_cast<float>(coeff) / de_quantizer;
    input[idx] = __float2int_rn(result);
}
