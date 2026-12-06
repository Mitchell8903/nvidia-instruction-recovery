// task: Float 1D Multitaper Spectral Estimation
// injection_type: safe

#include <cuda_runtime.h>

// args:   in (input data), taps (taper coefficients), out (output spectrum), N (length of input data), M (number of tapers)
// bounds: 0 <= i < N, 0 <= m < M
// launch: grid stride loop over m, block size at least M

__device__ float taper(float x, const float* taps, int M) {
    float sum = 0.0f;
    for (int k = 0; k < M; ++k) {
        sum += taps[k] * cos(2.0f * M_PI * k * x / M);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* in, const float* taps, float* out, int N, int M) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;

    float spectrum = 0.0f;
    for (long long i = 0; i < N; ++i) {
        spectrum += in[i] * taper(i * m / N, taps, M);
    }
    out[m] = spectrum / N;
}
