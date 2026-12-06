// task: Predictive deconvolution (estimate filter and apply), single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_signal: input signal array [N], filter: initial guess of the filter [M], output_signal: output signal array [N+M-1]
// bounds: N > 0, M > 0, input_signal[i] is a float, filter[j] is a float, output_signal[k] is a float
// launch: gridDim.x * blockDim.x >= N + M - 1, blockDim.x > 0

__device__ float dotProduct(float* x, float* y, int length) {
    float sum = 0.0f;
    for (int i = 0; i < length; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input_signal, float* filter, float* output_signal, int N, int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N + M - 1) {
        return;
    }

    if (idx < M - 1 || idx >= N) {
        output_signal[idx] = 0.0f;
        return;
    }

    float sum = dotProduct(&input_signal[idx - M], filter, M); // Out-of-bounds read here
    output_signal[idx] = sum;
}
