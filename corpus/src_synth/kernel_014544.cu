// task: CWT convolution with Gabor wavelet (1D, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_signal (float pointer), wavelet_coeffs (float pointer), output (float pointer)
// bounds: input_length must be a multiple of blockDim.x, num_waves is the number of Gabor waves
// launch: gridDim.x = ceil(input_length / blockDim.x), blockDim.x = size of each thread block

__device__ float gabor_wavelet(float x, float freq, float sigma) {
    return exp(-0.5 * pow(x / sigma, 2)) * cos(2 * M_PI * freq * x);
}

extern "C" __global__ void kernel_entry(
    const float* input_signal,
    const float* wavelet_coeffs,
    float* output,
    int input_length,
    int num_waves
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    long long idx = bid * blockDim.x + tid;

    if (idx >= input_length) return;

    float result = 0.0f;
    for (int wave_idx = 0; wave_idx < num_waves; ++wave_idx) {
        float freq = wavelet_coeffs[wave_idx * 2];
        float sigma = wavelet_coeffs[wave_idx * 2 + 1];
        float x = idx - bid * blockDim.x + tid;
        result += gabor_wavelet(x, freq, sigma);
    }

    // Injected vulnerability: missing __syncthreads()
    //output[idx] = result;

    // Original line without injection
    output[idx] = result;
}
