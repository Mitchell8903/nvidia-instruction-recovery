// task: Search `float` array for elements corresponding to a bitmask in a separate control array
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputArray (input float array), controlArray (control bitmask array)
// bounds: N - size of arrays, M - number of bits in each bitmask element, gridDim.x * blockDim.x >= N
// launch: 1D grid with at least as many blocks as there are elements in inputArray

__device__ bool checkBitMask(float value, char bitmask) {
    unsigned int intValue = __float_as_uint(value);
    for (int i = 0; i < 8; ++i) {
        if ((bitmask >> i) & 1 && (intValue >> (i * 4)) != 0) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(float* inputArray, char* controlArray, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float value = inputArray[idx];
    char bitmask = controlArray[idx / 8];

    if (checkBitMask(value, bitmask)) {
        // Perform some operation on the element
        inputArray[idx + 1] *= -1.0f; // Example oob write: negate the next element
    }
}
