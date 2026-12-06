// task: Inverse quantize 32x32 DCT coefficients (int32 input, float QP)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: pointer to input int32 32x32 DCT coefficients, out: pointer to output float 32x32 quantized values, qp: Quantization Parameter (int)
// bounds: in/out must be valid pointers for 32x32 elements
// launch: grid stride loop, 1 block per row

extern "C" __global__ void kernel_entry(int* in, float* out, int qp) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;

    // Bounds check
    if (row >= 32 || col >= 32) return;

    // Load input data
    long long index = static_cast<long long>(row * 32 + col);
    int coeff = in[index];

    // Inverse quantization
    float inv_quantized = static_cast<float>(coeff) / qp;

    // Store output data
    out[index] = inv_quantized;
}
