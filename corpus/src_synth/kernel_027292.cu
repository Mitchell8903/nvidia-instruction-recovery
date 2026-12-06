// task: Quantize 8x8 block of coefficients using pre-computed log-quantization table (float to int, constant memory table)
// injection_type: oob_read

// args:   x[] - input float coefficients (8x8 block), q_table[] - log-quantization table (constant memory)
// bounds: 0 <= x[i] < 1 for all i; q_table is precomputed and contains quantization levels
// launch: gridDim.x * blockDim.x must be at least 64

extern "C" __global__ void kernel_entry(float* x, int8_t* q_table, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    const int block_row = idx / 8;
    const int block_col = idx % 8;
    const int linear_idx = block_row * 8 + block_col;

    // Bounds check
    if (block_row < 8 && block_col < 8) {
        float coeff = x[linear_idx];
        int quantized_value = q_table[(int)(coeff * 256.0f)]; // Assuming table is normalized to [0, 255]
        output[linear_idx] = static_cast<float>(quantized_value);
    }

    // OOB read vulnerability
    if (block_row == 7 && block_col == 8) {
        int oob_index = linear_idx + 1; // Out-of-bounds access
        float out_of_bounds_value = x[oob_index]; // This will cause an out-of-bounds read
    }
}
