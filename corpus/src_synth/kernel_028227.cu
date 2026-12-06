// task: Compute magnitude squared (power) directly from complex float FFT output
// injection_type: safe

// args:   x (input real part of FFT), y (input imaginary part of FFT), output (output array to store magnitudes)
// bounds: x and y have dimensions [gridDim.x * blockDim.x] each, output has dimensions [gridDim.x * blockDim.x]
// launch: 1D grid, 1D block

#include <cuda_runtime.h>

__device__ float magnitude_squared(float real, float imag) {
    return real * real + imag * imag;
}

extern "C" __global__ void kernel_entry(const float* x, const float* y, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        output[idx] = magnitude_squared(x[idx], y[idx]);
    }
}
