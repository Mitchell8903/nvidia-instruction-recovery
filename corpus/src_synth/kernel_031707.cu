// task: Harmonic distortion index calculation (THD, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   signal: input signal array of floats
// bounds: signal size is a multiple of blockDim.x * gridDim.x
// launch: 1D launch with gridDim.x and blockDim.x as powers of two

__device__ float harmonic_mean(int n, float* data) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += 1.0f / data[i];
    }
    return n / sum;
}

extern "C" __global__ void kernel_entry(float* signal, float* thd_result, int signal_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= signal_size) {
        return;
    }

    float mean_value = 0.0f;
    for (int i = 1; i <= 5; ++i) { // Calculate harmonic mean of next 5 samples
        int offset = idx + i * blockDim.x * gridDim.x;
        if (offset < signal_size) {
            mean_value += 1.0f / signal[offset];
        }
    }

    float thd = harmonic_mean(5, &signal[idx]) - mean_value;
    thd_result[idx] = thd; // Removed the check
}
