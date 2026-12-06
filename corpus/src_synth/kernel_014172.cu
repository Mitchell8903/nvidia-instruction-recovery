// task: 1D inverse Sym4 DWT on float data (out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array of floats, output: output array of floats, length: number of elements in the arrays
// bounds: input and output arrays are of the same size
// launch: gridDim.x * blockDim.x must be at least length

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    const float x = input[idx];
    const float a0 = 0.5f * (x + input[(idx + 1) % length]);
    const float a1 = 0.5f * (x - input[(idx + 1) % length]);

    output[idx] = a0;
    output[(idx + length / 2) % length] = a1;
}
