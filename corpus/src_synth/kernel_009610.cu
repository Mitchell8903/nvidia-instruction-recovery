// task: Deconvolute overlapping isotopic envelopes using Bayesian inference (float, iterative, batched)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input data to deconvolute, float* [N]
//         kernel: convolution kernel, float* [K]
//         output: output data after deconvolution, float* [N]
// bounds: N > 0, K > 0, N >= K
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, 
//         blockDim.x should be a multiple of the kernel size

extern "C" __global__ void kernel_entry(float* data, float* kernel, float* output) {
    const int N = gridDim.x * blockDim.x;
    const int K = gridDim.y * blockDim.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int j = idx - k;
        if (j >= 0 && j < N) {
            sum += data[j] * kernel[k];
        }
    }
    output[idx] = sum;
}
