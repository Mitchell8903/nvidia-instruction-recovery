// task: Inverse quantize 16x16 DCT coefficients (int16, power-of-2 QP, bit-shift)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ inline int16_t inverse_quantize(int16_t coeff, int8_t QP) {
    return coeff * (1 << QP);
}

extern "C" __global__ void kernel_entry(const short* input, short* output, const char* scale) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256) return;

    int8_t qscale = scale[idx / 16];
    output[idx] = inverse_quantize(input[idx], qscale); // Original line
    output[idx + 1] = 0; // Injected out-of-bounds write
}
