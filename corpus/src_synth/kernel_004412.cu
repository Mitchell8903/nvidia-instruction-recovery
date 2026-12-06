// task: LSD Radix sort floats (IEEE 754 bit manipulation)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform LSD Radix sort on floating-point numbers using bit manipulation
    unsigned int bits = __float_as_uint(input_data[idx]); // Vulnerable line: out-of-bounds read if idx == n-1
    unsigned int sign = (bits >> 31) & 0x1;
    unsigned int exponent = (bits >> 23) & 0xFF;
    unsigned int fraction = bits & 0x7FFFFF;

    // Adjust for bias
    exponent -= 126; // Subtract 126 to get the correct exponent

    // Reconstruct the float after sorting
    unsigned int sorted_bits = (sign << 31) | (exponent << 23) | fraction;
    output_data[idx] = __uint_as_float(sorted_bits);
}
