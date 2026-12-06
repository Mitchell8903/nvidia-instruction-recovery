// task: Calculate batched 2D float power spectrum from complex float2 FFT output
// injection_type: safe

#include <cuda_runtime.h>

// args:   c: input complex 2D FFT output, n1: size of first dimension, n2: size of second dimension, out: output power spectrum
// bounds: 0 <= i < n1, 0 <= j < n2
// launch: gridDim.x * blockDim.x >= n1, gridDim.y * blockDim.y >= n2
extern "C" __global__ void kernel_entry(float2* c, int n1, int n2, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < n1 && j < n2) {
        float2 val = c[i + j * n1];
        out[i + j * n1] = val.x * val.x + val.y * val.y; // Power spectrum calculation
    }
}
