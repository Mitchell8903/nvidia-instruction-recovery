// task: Perform spectral deconvolution using iterative fitting (float, batched)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_signal: input signal of shape (batch_size, signal_length)
// bounds: 0 <= i < batch_size, 0 <= j < signal_length
// launch: gridDim.x * blockDim.x >= batch_size

__device__ float dot_product(float* a, float* b, int length) {
    float sum = 0.0f;
    for (int k = 0; k < length; ++k) {
        sum += a[k] * b[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input_signal, float* output_signal, int batch_size, int signal_length, float* kernel, float* deconv_kernel, float learning_rate) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    for (int j = 0; j < signal_length; ++j) {
        float prediction = dot_product(input_signal + idx * signal_length, kernel, signal_length);
        float error = input_signal[idx * signal_length + j] - prediction;
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        deconv_kernel[j] += learning_rate * error * kernel[j];
    }
}
