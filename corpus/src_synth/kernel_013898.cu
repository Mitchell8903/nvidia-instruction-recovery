// task: Batched float 1D Real FFT with Hanning window application
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input/output array, n: size of the array, window: Hanning window array, stride: stride between elements in the arrays
// bounds: 0 <= i < n, 0 <= j < n, 0 <= k < 2*n
// launch: (n/256 + 1) * block_size, 1, 1

__device__ float hanning_window(int i, int n) {
    return 0.5f * (1.0f - cos(2.0f * M_PI * i / (n - 1)));
}

extern "C" __global__ void kernel_entry(float* data, const float* window, int n, int stride) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;

    float re = 0.0f;
    float im = 0.0f;

    for (int i = 0; i <= n; ++i) { // Change to include one past the end
        int idx = i * stride + k;
        if (idx < 0 || idx >= 2 * n) continue;

        re += window[i] * data[idx];
        im += window[i] * data[idx + n];
    }

    data[k] = re;
}
