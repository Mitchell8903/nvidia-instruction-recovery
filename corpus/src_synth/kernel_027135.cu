// task: Fuse 8x8 `float` DCT with watermark embedding using texture memory for quantization tables.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input DCT coefficients (char), output: watermarked DCT coefficients (char), width: image width in pixels, height: image height in pixels, watermark: watermark data (float), quant_table: quantization table (short)
// bounds: width and height must be multiples of 8
// launch: grid size is (height/8, width/8), block size is (8, 8)

__device__ float apply_watermark(float dct_coeff, float watermark, short quant_value) {
    return dct_coeff + watermark / quant_value;
}

extern "C" __global__ void kernel_entry(const char* input, char* output, int width, int height, const float* watermark, const short* quant_table) {
    const long long idx = blockIdx.y * 8 * width + blockIdx.x * 8 + threadIdx.y * 8 + threadIdx.x;
    if (idx >= width * height) return;

    const float dct_coeff = __ldg(&input[idx]);
    const float watermark_value = __ldg(&watermark[idx / 64 * 8 + idx % 64 + 1]); // Out-of-bounds read
    const short quant_value = __ldg(&quant_table[idx / 64 * 8 + idx % 64]);

    const float watermarked_coeff = apply_watermark(dct_coeff, watermark_value, quant_value);
    output[idx] = static_cast<char>(watermarked_coeff); // Assuming the range of dct_coeff is within char's representable values
}
