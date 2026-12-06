// task: Apply dead-zone dequantization to 8x8 DCT coefficients (int to float, global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   coefficients: input 8x8 DCT coefficients in int format
// bounds: coefficients is at least 8x8 elements long
// launch: grid stride loop, block size up to 8x8

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(int* coefficients, float* output) {
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx >= 64) return; // Ensure within bounds

    int coeff = coefficients[idx];
    float dequantized;

    // Dead-zone dequantization
    if (coeff > -10 && coeff < 10) {
        dequantized = 0.0f;
    } else {
        coeff -= 10;
        coeff *= 2.0f;
        dequantized = coeff * coeff / 4096.0f;
        dequantized = clamp(dequantized, -1.0f, 1.0f);
    }

    output[idx] = dequantized;
}
