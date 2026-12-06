// task: Float 1D Discrete Fourier Transform (DFT, direct sum)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = input[idx];
}
