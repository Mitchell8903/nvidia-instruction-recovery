// task: Perform 1D Stockham IFFT for float2 data in global memory
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float2 complex_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

extern "C" __global__ void kernel_entry(
    float* real,
    float* imag,
    int n,
    int stride
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    long long k = 0;
    while (k < n / 2) {
        long long j = idx ^ (1LL << k);
        if (j > idx) {
            float2 temp_real = make_float2(real[idx], imag[idx]);
            real[idx] = real[j] - temp_real.x * cos(k * M_PI / n) + temp_real.y * sin(k * M_PI / n); // Out-of-bounds read here
            imag[idx] = imag[j] - temp_real.x * sin(k * M_PI / n) - temp_real.y * cos(k * M_PI / n);
            real[j] = real[j] + temp_real.x * cos(k * M_PI / n) - temp_real.y * sin(k * M_PI / n);
            imag[j] = imag[j] + temp_real.x * sin(k * M_PI / n) + temp_real.y * cos(k * M_PI / n);
        }
        k++;
    }

    __syncthreads();
}
