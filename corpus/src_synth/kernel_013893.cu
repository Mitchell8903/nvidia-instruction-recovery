// task: Float 2D Haar Wavelet Transform (DWT, column pass)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input array, output: Output array, size: Size of the input array
// bounds: input and output arrays must be at least 2*size long, size must be a power of 2
// launch: gridDim.x * blockDim.x >= size / 2

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size / 2) return;

    const int a_idx = 2 * idx;
    const int b_idx = a_idx + 1; // Out-of-bounds read: change to `a_idx`

    const float a = input[a_idx];
    const float b = input[b_idx];

    output[idx] = a - b;
}
