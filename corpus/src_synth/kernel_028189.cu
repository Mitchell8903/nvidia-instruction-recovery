// task: Compute log-power spectrum from 1024-point half FFT power
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_ptr (float*): Input array of complex numbers, size 1024
// bounds: N/A
// launch: gridDim.x * blockDim.x == 512

extern "C" __global__ void kernel_entry(float* out_ptr, float* in_ptr) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 512) {
        float real = in_ptr[idx * 2];
        float imag = in_ptr[idx * 2 + 1];
        float power = real * real + imag * imag;
        out_ptr[idx] = logf(power); // Removed atomic guard
    }
}
