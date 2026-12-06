// task: Cross-correlation between two `float` audio signals using FFT
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   sig1: input signal 1, sig2: input signal 2, out: output correlation, n: length of signals
// bounds: n > 0 and both sig1 and sig2 have at least n elements, out has space for n elements
// launch: gridDim.x = blockDim.x = ceil(n / blockDim.x)

extern "C" __global__ void kernel_entry(const float* sig1, const float* sig2, float* out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (long long i = 0; i < n; ++i) {
        long long j = (idx - i + n) % n;
        sum += sig1[j] * sig2[i];
    }
    out[idx] = sum; // Removed atomicWrite and if condition
}
