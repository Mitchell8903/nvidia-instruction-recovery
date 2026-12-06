// task: N-tap FIR filter for `float` stereo audio (interleaved, out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input audio signal, taps: filter coefficients, y: output audio signal
// bounds: 0 <= i < gridDim.x * blockDim.x (i is sample index), 0 <= t < 2*n_taps
// launch: N_taps must be a power of two
extern "C" __global__ void kernel_entry(float* x, float* taps, float* y, int n_samples, int n_taps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_samples) return;

    __shared__ float shared_taps[256];
    if (threadIdx.x < n_taps) {
        shared_taps[threadIdx.x] = taps[threadIdx.x];
    }
    if (threadIdx.x < 128) {
        shared_taps[256 + threadIdx.x] = taps[n_taps + threadIdx.x];
    }
    __syncthreads();

    float sum_l = 0.0f, sum_r = 0.0f;
    for (int t = 0; t < n_taps; t += 2) {
        int idx_l = i - t;
        int idx_r = i + 1 - t;
        if (idx_l >= 0 && idx_l < n_samples) sum_l += shared_taps[t] * x[idx_l * 2];
        if (idx_r >= 0 && idx_r < n_samples) sum_r += shared_taps[t + 1] * x[idx_r * 2 + 1]; // oob read
    }

    y[i * 2] = sum_l;
    y[i * 2 + 1] = sum_r;
}
