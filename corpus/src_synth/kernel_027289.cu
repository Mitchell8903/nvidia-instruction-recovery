// task: Scalar dequantization of 8x8 DCT coefficients (short to float, JPEG quantization table, global memory)
// injection_type: safe

// args:   dct_coeffs: input short array of 64 DCT coefficients, q_table: input short array of 64 quantization table values, out: output float array of 64 dequantized coefficients
// bounds: dct_coeffs and q_table must be at least 64 elements long, out must be at least 64 elements long
// launch: blockDim.x * blockDim.y * blockDim.z should be at least 64, gridDim.x * gridDim.y * gridDim.z should be exactly 1

extern "C" __global__ void kernel_entry(short* dct_coeffs, short* q_table, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    short dct_coeff = dct_coeffs[idx];
    short q_val = q_table[idx];
    float dequantized = static_cast<float>(dct_coeff) * q_val;
    out[idx] = dequantized;
}
