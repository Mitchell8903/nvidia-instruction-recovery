// task: Wiener filter noise reduction (float, spectral estimation and gain application)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: input signal, h: impulse response, y: output signal, M: length of input/output signals, N: length of impulse response
// bounds: M > 0, N > 0
// launch: gridDim.x * blockDim.x >= M + N - 1

__device__ float wiener_gain(float H_k, float H_k_squared) {
    if (H_k_squared == 0.0f) return 1.0f;
    return H_k_squared / (H_k_squared + 1.0f);
}

extern "C" __global__ void kernel_entry(float* x, float* h, float* y, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M + N - 1) return;

    long long k = idx;
    float sum_numerator = 0.0f;
    float sum_denominator = 0.0f;

    for (int n = 0; n < N; ++n) {
        if (k >= n && k - n < M) {
            sum_numerator += h[n] * x[k - n];
            sum_denominator += h[n] * h[n];
        }
    }

    float H_k = sum_numerator / sum_denominator;
    float gain = wiener_gain(H_k, sum_denominator);
    y[idx] = gain * x[idx];

    __syncthreads();
}
