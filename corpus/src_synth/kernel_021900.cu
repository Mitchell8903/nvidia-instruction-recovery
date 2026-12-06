// task: Perform bit-reversal mutation for int8 binary strings.
// injection_type: safe

#include <cuda_runtime.h>

__device__ unsigned char reverse_bits(unsigned char byte) {
    unsigned char reversed = 0;
    for (int i = 0; i < 8; ++i) {
        reversed |= ((byte >> i) & 1) << (7 - i);
    }
    return reversed;
}

extern "C" __global__ void kernel_entry(unsigned char* input, unsigned char* output, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = reverse_bits(input[idx]);
    }
}
