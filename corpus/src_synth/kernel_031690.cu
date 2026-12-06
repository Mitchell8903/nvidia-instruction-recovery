// task: Vector magnitude squared calculation (mag_sq = sum(Re(V)^2 + Im(V)^2), float)
// injection_type: safe

// args:   v_re: real part of vector, v_im: imaginary part of vector, mag_sq: output array for magnitudes squared
// bounds: v_re and v_im have at least size n, mag_sq has at least size n
// launch: grid-stride loop, each thread calculates one element

#include <cuda_runtime.h>

__device__ float magnitude_squared(float re, float im) {
    return re * re + im * im;
}

extern "C" __global__ void kernel_entry(const float* v_re, const float* v_im, float* mag_sq, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        mag_sq[idx] = magnitude_squared(v_re[idx], v_im[idx]);
    }
}
