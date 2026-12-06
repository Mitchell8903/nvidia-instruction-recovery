// task: Decode Morton codes back to 2D coordinates (uint to float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   mortonCode (unsigned int), x (float), y (float)
// bounds: Morton codes are valid for non-negative integers.
// launch: Grid-stride loop with no assumptions on block size.

__device__ float bitsToFloat(unsigned int bits) {
    unsigned int sign = bits >> 31;
    unsigned int exponent = ((bits >> 23) & 0xFF) - 127 + 126; // Adjust bias
    unsigned int fraction = bits & 0x7FFFFF;
    fraction |= 0x800000; // Set implicit leading bit
    return (sign ? -1.0f : 1.0f) * ldexp(float(fraction), exponent);
}

extern "C" __global__ void kernel_entry(unsigned int* mortonCodes, float* x, float* y, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    unsigned int code = mortonCodes[idx];
    unsigned int xx = ((code & 0x55555555) << 1);
    unsigned int yy = ((code & 0xaaaaaaaa) >> 1);

    x[idx] = bitsToFloat(xx);
    y[idx] = bitsToFloat(yy);
}
