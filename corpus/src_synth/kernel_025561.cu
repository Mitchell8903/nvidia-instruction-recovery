// task: Element-wise addition with scalar (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* output, const float* input, int size - output array, input array, size of arrays
// bounds: size > 0
// launch: size must be a multiple of blockDim.x

extern "C" __global__ void kernel_entry(float* output, const float* input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx];
    }
}
