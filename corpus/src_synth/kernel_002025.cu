// task: Calculate 1D float power spectrum from complex float2 FFT output
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   fft_output: [complex float2] - Input FFT output array
// bounds: fft_length must be a power of 2, grid and block sizes are flexible
// launch: gridDim.x * blockDim.x >= fft_length

extern "C" __global__ void kernel_entry(float2* fft_output, float* power_spectrum, int fft_length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= fft_length / 2) { // Remove the bounds check
        float real_part = fft_output[idx].x;
        float imag_part = fft_output[idx].y;
        float magnitude_squared = real_part * real_part + imag_part * imag_part;
        power_spectrum[idx] = magnitude_squared;
    }
}
