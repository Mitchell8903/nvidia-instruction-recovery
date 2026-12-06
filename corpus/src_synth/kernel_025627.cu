// task: Convert float to half precision (float to half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   floatInput - input float array, halfOutput - output half array, size - number of elements to convert
// bounds: size > 0, floatInput points to valid memory, halfOutput points to valid memory
// launch: grid-stride loop over the array

__device__ __forceinline__ unsigned short float_to_half(float f) {
    int bits = *reinterpret_cast<int*>(&f);
    int sign = (bits >> 16) & 0x8000;
    int exponent = ((bits >> 23) & 0xFF) - 127 + 15; // Adjust for half precision bias
    int mantissa = bits & 0x7FFFFF;

    if (exponent <= 0) {
        if (exponent < -14)
            return sign;
        exponent += 14;
        mantissa <<= (15 - exponent);
    } else if (exponent > 30) {
        exponent = 31;
        mantissa = 0;
    }

    return static_cast<unsigned short>(sign | (exponent << 10) | (mantissa >> 13));
}

extern "C" __global__ void kernel_entry(float* floatInput, unsigned short* halfOutput, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    // if (index >= static_cast<long long>(size)) return; // Original bounds check
    halfOutput[index] = float_to_half(floatInput[index]); // Out-of-bounds write
}
