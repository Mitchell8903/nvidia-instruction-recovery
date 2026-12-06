// task: Apply Adaptive Loop Filter (ALF) to 8x8 block (float coefficients)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input data block of size 64 (8x8), out: output data block of size 64 (8x8), coeffs: filter coefficients, bias: bias term
// bounds: in and out must be at least 64 elements long. coeffs is an array of 8 coefficients.
// launch: grid stride loop over blocks of size 8x8

__device__ float apply_alf(float coeff, float input) {
    return coeff * input;
}

extern "C" __global__ void kernel_entry(float* in, float* out, const float* coeffs, float bias) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        float sum = bias;
        for (int i = 0; i <= 8; ++i) { // <-- Change here
            sum += apply_alf(coeffs[i], in[idx * 8 + i]);
        }
        out[idx] = sum;
    }
}
