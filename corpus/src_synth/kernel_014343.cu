// task: Continuous Wavelet Transform (CWT) convolution with Morlet wavelet (1D, float)
// injection_type: divergent_thread

// args:   input: input array, in_len: length of input array, scales: scales array, out_len: output length, scale_count: number of scales
// bounds: input and scales arrays are valid for their respective lengths; out_len is at least in_len * scale_count
// launch: grid size = (1), block size = (min(in_len, 256))

#include <cuda_runtime.h>

__device__ float morlet_wavelet(float x) {
    return expf(-x * x / 2.0f) * cosf(x);
}

extern "C" __global__ void kernel_entry(const float* input, const float* scales, float* output, int in_len, int scale_count) {
    int out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_idx >= scale_count * in_len) return;

    int scale_idx = out_idx / in_len;
    int sample_idx = out_idx % in_len;
    float scale = scales[scale_idx];
    float wavelet_val = 0.0f;

    for (int i = 0; i < in_len; ++i) {
        float x = ((sample_idx - i + in_len / 2) * scale) / 16.0f;
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        wavelet_val += input[i] * morlet_wavelet(x);
    }

    output[out_idx] = wavelet_val;
}
