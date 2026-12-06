// task: Fused pre-emphasis, windowing, and zero-padding for float frame
// injection_type: safe

#include <cuda_runtime.h>

// args:   in[] - input signal, out[] - output signal, fs - sampling frequency, win_len - window length, delay - pre-emphasis delay
// bounds: 0 <= i < n, where n is the number of frames
// launch: gridDim.x * blockDim.x == n

__device__ float hamming(float x) {
    return 0.54f - 0.46f * cos(2 * M_PI * x);
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int fs, int win_len, int delay) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= gridDim.x * blockDim.x) return;

    const int N = win_len + delay;
    __shared__ float sh_win[128];

    // Load window coefficients into shared memory
    if (threadIdx.x < win_len) {
        sh_win[threadIdx.x] = hamming((float)threadIdx.x / win_len);
    }
    __syncthreads();

    if (i - delay >= 0 && i - delay < gridDim.x * blockDim.x) {
        float sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            int idx = (i - delay + j) % (gridDim.x * blockDim.x);
            if (idx >= 0 && idx < gridDim.x * blockDim.x) {
                sum += in[idx] * sh_win[j];
            }
        }
        out[i] = sum;
    }
}
