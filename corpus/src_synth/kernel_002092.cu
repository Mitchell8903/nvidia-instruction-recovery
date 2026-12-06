// task: Calculate batched 1D float power spectrum from complex float2 FFT output
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x[2*n]: input complex float2 array, n: half-length of FFT
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= 2 * n

__device__ __forceinline__ float powerSpectrum(float x_re, float x_im) {
    return (x_re * x_re) + (x_im * x_im);
}

extern "C" __global__ void kernel_entry(float* x, float* out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2 * n) return;

    float re = x[2 * idx];
    float im = x[2 * idx + 1];

    float p = powerSpectrum(re, im);

    // Removed __syncthreads()
    out[idx] = p;  // Race here
}
