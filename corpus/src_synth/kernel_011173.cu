// task: Convert int8 array to boolean array (non-zero to true).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input int8 array, output: output boolean array
// bounds: input and output arrays must have the same length
// launch: grid-stride loop with 1D blocks

__device__ bool int8_to_bool(int8_t val) {
    return val != 0;
}

extern "C" __global__ void kernel_entry(int8_t* input, bool* output, size_t len) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        output[idx] = int8_to_bool(input[idx]);
    }
}
