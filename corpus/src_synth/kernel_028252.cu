// task: Compute phase spectrum from 1024-point half FFT output
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in (input array of complex floats), out (output array of float)
// bounds: in must be of size 1024, out must be of size 1024
// launch: gridDim.x * blockDim.x >= 1024

__device__ void compute_phase(float x_re, float x_im, float* out) {
    float phase = atan2f(x_im, x_re);
    out[threadIdx.x] = phase;
}

extern "C" __global__ void kernel_entry(const float* in_real, const float* in_imag, float* out) {
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= 1024) return;

    float x_re = in_real[idx];
    // Removed the synchronization barrier here
    float x_im = in_imag[idx];

    compute_phase(x_re, x_im, out);
}
