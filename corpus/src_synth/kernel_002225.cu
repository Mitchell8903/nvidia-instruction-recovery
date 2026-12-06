// task: Perform 1D out-of-place double2 FFT with dynamic length calculation at runtime
// injection_type: safe

#include <cuda_runtime.h>

struct complex2 {
    double real;
    double imag;
};

__device__ inline complex2 add(const complex2& a, const complex2& b) {
    return {a.real + b.real, a.imag + b.imag};
}

__device__ inline complex2 sub(const complex2& a, const complex2& b) {
    return {a.real - b.real, a.imag - b.imag};
}

__device__ inline complex2 mul(const complex2& a, const complex2& b) {
    double real = a.real * b.real - a.imag * b.imag;
    double imag = a.real * b.imag + a.imag * b.real;
    return {real, imag};
}

extern "C" __global__ void kernel_entry(double* in_real, double* in_imag, double* out_real, double* out_imag, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    complex2 x = {in_real[idx], in_imag[idx]};
    complex2 y;
    double theta;
    for (int k = 0; k < length; k++) {
        theta = -2.0 * M_PI * k * idx / length;
        y = mul(x, {cos(theta), sin(theta)});
        __syncthreads();
        // Perform out-of-place FFT here
        // ...
    }

    out_real[idx] = x.real;
    out_imag[idx] = x.imag;
}
