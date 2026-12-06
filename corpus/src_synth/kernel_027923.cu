// task: Calculate power spectrum from `float` complex FFT output (C[i]=re*re+im*im)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculate_power_spectrum(const float re, const float im) {
    return re * re + im * im;
}

extern "C" __global__ void kernel_entry(float* C, const int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        const float re = C[idx * 2];
        const float im = C[idx * 2 + 1];
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        C[idx] = calculate_power_spectrum(re, im);
    }
}
