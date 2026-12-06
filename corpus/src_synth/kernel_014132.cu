// task: 1D forward Db4 DWT on half data (out-of-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x [input signal], N [signal length], y [output signal]
// bounds: N is a power of two
// launch: gridDim.x * blockDim.x must be at least N / 2

__device__ float db4_scale(float x) {
    const float sqrt3 = 1.7320508075688772f;
    return x * (sqrt3 - 1) / 2;
}

__device__ float db4_shift(float x) {
    const float sqrt3 = 1.7320508075688772f;
    return x * (sqrt3 + 1) / 2;
}

extern "C" __global__ void kernel_entry(const float* __restrict__ x, int N, float* __restrict__ y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    long long i = idx;
    long long j = N - idx; // Change from N - idx - 1 to N - idx

    float a0 = db4_scale(x[i]);
    float a1 = x[j];
    float b0 = db4_shift(x[i]);
    float b1 = db4_scale(x[j]);

    y[i] = a0 + a1;
    y[j] = b0 - b1; // Change from y[j] to y[j + 1]
}
