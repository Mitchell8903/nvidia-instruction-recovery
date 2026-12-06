// task: Perform a Morton code calculation using `__byte_perm` (uint, bit manipulation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input uint value to convert to Morton code
// bounds: value must be within the range of a 32-bit unsigned integer
// launch: grid-stride loop across elements, block size can vary

__device__ uint morton_encode(uint x) {
    x = (x | (x << 16)) & 0xFF00FF00;
    x = (x | (x << 8)) & 0xF0F0F0F0;
    x = (x | (x << 4)) & 0xCCCCCCCC;
    x = (x | (x << 2)) & 0x33333333;
    return x;
}

extern "C" __global__ void kernel_entry(const uint* input, uint* output, size_t num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < num_elements) {
        output[idx] = morton_encode(input[idx]);
        idx += gridDim.x * blockDim.x;
    }
}
