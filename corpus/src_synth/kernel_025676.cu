// task: Apply lookup table for arbitrary mapping (int to int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   lut: lookup table; input: array of integers; output: array of integers
// bounds: none
// launch: grid-stride loop, all threads must participate

__device__ int apply_lut(const int* lut, int input) {
    // Bounds check for the lookup table access
    if (input < 0 || input >= 256) return -1; // Assuming lut is of size 256
    return lut[input];
}

extern "C" __global__ void kernel_entry(const int* lut, const int* input, int* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = apply_lut(lut, input[idx]);
}
