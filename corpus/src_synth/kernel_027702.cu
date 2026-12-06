// task: Inverse quantize 8x8 DCT coefficients (int16, multiply-shift, per-block QP, warp-level)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ __forceinline__ char clamp(char val, char min_val, char max_val) {
    return val < min_val ? min_val : (val > max_val ? max_val : val);
}

extern "C" __global__ void kernel_entry(short* input_dct_coefs, char* output_quantized, int block_qp, int warp_qp) {
    const int tile_size = 8;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for coefficient access
    if (idx <= tile_size * tile_size) {  // Change '<' to '<=' to introduce out-of-bounds READ
        short coeff = input_dct_coefs[idx];

        // Calculate inverse quantization using multiply-shift method
        char quantized_coeff = static_cast<char>(static_cast<long long>(coeff) * block_qp >> 16);
        quantized_coeff += warp_qp;

        // Clamp the output to valid char range
        quantized_coeff = clamp(quantized_coeff, -128, 127);

        // Store the result in global memory
        output_quantized[idx] = quantized_coeff;
    }
}
