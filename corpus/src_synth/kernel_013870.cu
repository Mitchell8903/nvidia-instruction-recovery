// task: Double 1D Complex FFT (out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input complex array of size N, y: output complex array of size N
// bounds: N is a power of two
// launch: gridDim.x * blockDim.x >= N

__device__ float cabs(float real, float imag) {
    return sqrtf(real * real + imag * imag);
}

__device__ void cmul(float* creal, float* cimag, float ar, float ai, float br, float bi) {
    *creal = ar * br - ai * bi;
    *cimag = ar * bi + ai * br;
}

extern "C" __global__ void kernel_entry(const float* x_real, const float* x_imag, float* y_real, float* y_imag, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds check
    // if (idx >= N) return;

    float* y_real_p = &y_real[idx];
    float* y_imag_p = &y_imag[idx];

    *y_real_p = x_real[idx];  // Original line
    *y_imag_p = -x_imag[idx];  // Original line

    // Introduce out-of-bounds read by shifting the index by +1
    *y_real_p += x_real[idx + 1];  // Out-of-bounds read
}
