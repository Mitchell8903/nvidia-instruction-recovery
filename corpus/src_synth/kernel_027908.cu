// task: Apply a custom window function to `float` audio samples (e.g., Hann, Blackman)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float hanning_window(int n, int N) {
    return 0.5f * (1.0f - cos(2.0f * M_PI * n / (float)(N - 1)));
}

extern "C" __global__ void kernel_entry(float* input_samples, float* output_samples, int N) {
    int idx = threadIdx.x;
    if (idx < N) {
        float window_value = hanning_window(idx, N);
        // Missing __syncthreads() here
        output_samples[idx] = input_samples[idx] * window_value;
    }
}
