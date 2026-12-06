// task: Standard Normal Probability Density Function (PDF) calculation (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float x - input value for which to calculate the PDF
// bounds: none
// launch: any valid grid/block size

__device__ float pdf(float x) {
    const float one_over_sqrt_two_pi = 0.3989422804014327f;
    return one_over_sqrt_two_pi * exp(-0.5f * x * x);
}

extern "C" __global__ void kernel_entry(float* output, float* input, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = pdf(input[idx]);
    }
}
