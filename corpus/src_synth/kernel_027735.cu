// task: Perform `__popc` (population count) on an 8x8 block of quantized coefficients to find non-zeros (int16)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input data, output: pointer to output data
// bounds: input points to an array of size at least 8x8*2 (int16)
// launch: gridDim.x * blockDim.x >= 8, gridDim.y * blockDim.y >= 8

extern "C" __global__ void kernel_entry(const short* input, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) { // 8x8 block
        short value = input[idx];
        int count = __popc(value);
        output[idx] = count;
    }
}
