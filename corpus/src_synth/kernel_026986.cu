// task: Simulate JPEG compression (quantization) on 8x8 `float` DCT blocks.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_dct_block[64]: input 8x8 DCT block, output_quantized[64]: output quantized 8x8 DCT block, quant_table[64]: quantization table
// bounds: input and output blocks must be of size 64 floats, quant_table is of size 64 shorts
// launch: gridDim.x * blockDim.x must be at least 1

extern "C" __global__ void kernel_entry(float* input_dct_block, float* output_quantized, const short* quant_table) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    // Quantize the DCT block
    output_quantized[idx] = input_dct_block[idx] / static_cast<float>(quant_table[idx]);
}
