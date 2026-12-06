// task: 1D inverse Db4 DWT with half input and float output
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in - input array of floats, out - output array of floats, N - number of elements
// bounds: N must be a power of 2
// launch: grid stride loop with sync after each step

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    const int n = N / 2;
    const float h0 = 1.0f / 4.0f;
    const float h1 = 3.0f / 4.0f;
    const float h2 = -3.0f / 4.0f;
    const float h3 = 1.0f / 4.0f;

    __shared__ float s[32];

    if (idx < n) {
        s[threadIdx.x] = in[idx * 2];
    } else {
        s[threadIdx.x] = in[(n - 1 - idx) * 2 + 1];
    }
    __syncthreads();

    const int t = threadIdx.x;
    float a0, a1, a2, a3;

    if (t == 0) {
        a0 = h0 * s[t] + h1 * s[t + 1];
        a1 = h2 * s[t] + h3 * s[t + 1];
        a2 = h3 * s[t] - h2 * s[t + 1];
        a3 = h1 * s[t] - h0 * s[t + 1];
    } else {
        a0 = h0 * s[t] + h1 * s[t + 1];
        a1 = h2 * s[t] + h3 * s[t + 1];
        a2 = h3 * s[t] - h2 * s[t + 1];
        a3 = h1 * s[t] - h0 * s[t + 1];
    }

    __syncthreads();

    if (t == 0) {
        out[idx] = a0;
        out[idx + n / 4] = a1;
        out[idx + n / 2] = a2;
        out[idx + 3 * n / 4] = a3;
        out[n] = a0; // Out-of-bounds write
    }
}
