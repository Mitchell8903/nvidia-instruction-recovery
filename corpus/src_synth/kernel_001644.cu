// task: Fused FFN linear layer (MatMul + Bias + GELU) for float32
// injection_type: oob_write

// args:   input_ptr (float*): Input data, output_ptr (float*): Output data, weight_ptr (float*): Weight matrix, bias_ptr (float*): Bias vector
// bounds: grid size is [batch_size], block size is [output_size]
// launch: kernel must be launched with the same grid and block sizes

extern "C" __global__ void kernel_entry(float* input_ptr, float* output_ptr, float* weight_ptr, float* bias_ptr) {
    const int batch_idx = blockIdx.x;
    const int output_idx = threadIdx.x;

    if (output_idx >= blockDim.x) return;

    float out_val = 0.0f;
    for (int i = 0; i < blockDim.y; ++i) {
        out_val += input_ptr[batch_idx * blockDim.y + i] * weight_ptr[i * blockDim.x + output_idx];
    }
    out_val += bias_ptr[output_idx];

    // GELU approximation
    const float x3 = out_val * out_val * 0.1070925523f;
    const float t = -0.4886817703f * (x3 + 1.0f);
    out_val *= 0.5f * (1.0f + t + expf(t));

    output_ptr[batch_idx * blockDim.x + output_idx + 1] = out_val; // OOB WRITE
}
