// task: Truncate 1D float2 IFFT output to original size
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to complex floats (input IFFT), output: pointer to real floats (output after truncation)
// bounds: input and output have the same length n
// launch: 1 block with exactly n threads

extern "C" __global__ void kernel_entry(float2* input, float* output) {
    const int n = blockDim.x;
    const int idx = threadIdx.x;

    // Bounds check for global memory access
    if (idx >= n) return;

    // Perform the truncation by copying the real part of the IFFT result
    if (idx % 2 == 0) { __syncthreads(); }
    output[idx] = input[idx].x;
}
