// task: Extract first 512 power bins from half 1024-point FFT output
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *fft_output, float *power_bins) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= 512) return;

    float real = fft_output[tid * 2];
    float imag = fft_output[tid * 2 + 1];

    // Calculate power bin
    float power_bin = real * real + imag * imag;

    // Store power bin in output array
    power_bins[tid] = power_bin;
}
