// task: Compute 1D batched R2C float FFT with padded input
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input real array, n - size of input, out - output complex array
// bounds: x and out are at least n elements long
// launch: 1D grid stride loop over n

__device__ float compute_real(int i) {
    return __sinf(i);
}

__device__ float compute_imag(int i) {
    return __cosf(i);
}

extern "C" __global__ void kernel_entry(float* x, int n, float2* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    out[idx].x = compute_real(idx);
    out[idx].y = compute_imag(idx);
}
