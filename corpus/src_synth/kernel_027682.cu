// task: DWT 9/7 lifting scheme for 16x16 block (float, 2 levels)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: 16x16 block of float data
// bounds: valid index range for input is [0, 15]
// launch: gridDim.x * blockDim.x must be >= 16 and gridDim.y * blockDim.y must be >= 16

__device__ float hpf(float a, float b, float c) {
    return (b - ((a + c) / 2.0f)) * 0.70710678118654757f;
}

__device__ void vlpf(float &a, float &b, float c, float d) {
    b += hpf(a, b, c);
    a -= hpf(c, d, b);
}

extern "C" __global__ void kernel_entry(float *input, float *output) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for global memory access
    if (row < 16 && col < 16) {
        // First level of lifting scheme
        vlpf(input[row * 16 + col], input[(row + 1) * 16 + col], input[(row + 2) * 16 + col], input[(row + 3) * 16 + col]);
        vlpf(input[row * 16 + col], input[row * 16 + (col + 1)], input[row * 16 + (col + 2)], input[row * 16 + (col + 3)]);
        // Second level of lifting scheme
        vlpf(input[row * 16 + col], input[(row + 4) * 16 + col], input[(row + 8) * 16 + col], input[(row + 12) * 16 + col]);
        vlpf(input[row * 16 + col], input[row * 16 + (col + 4)], input[row * 16 + (col + 8)], input[row * 16 + (col + 12)]);
    }

    // Write the result back to output
    if (row < 16 && col < 16) {
        output[row * 16 + col] = input[row * 16 + col]; // Intentional out-of-bounds write here
    }
}
