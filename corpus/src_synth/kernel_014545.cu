// task: CWT convolution with Cauchy wavelet (1D, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   signal: input signal, wavelet: Cauchy wavelet filter, output: convolution result
// bounds: signal must be at least as long as wavelet; output must have enough space to store the result
// launch: 1D grid-stride loop, block size determines number of output elements processed per thread

__device__ float cauchy_wavelet(float x) {
    if (x == 0.0f) return 0.0f;
    return 1.0f / (M_PI * x);
}

extern "C" __global__ void kernel_entry(const float* signal, const float* wavelet, float* output, int signal_length, int wavelet_length) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= signal_length - wavelet_length + 1) return;

    float sum = 0.0f;
    for (int j = 0; j < wavelet_length; ++j) {
        int idx = i + j;
        if (idx >= 0 && idx < signal_length) {
            sum += signal[idx] * cauchy_wavelet(static_cast<float>(idx - i));
        }
    }

    output[i] = sum;
}
