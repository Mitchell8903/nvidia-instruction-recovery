// task: Calculate t-statistics for individual regression coefficients (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input array of float values [n_samples x n_features]
// bounds: n_samples > 0, n_features > 0
// launch: grid-stride loop with block size (blockSizeX, 1)
extern "C" __global__ void kernel_entry(float* data, int n_samples, int n_features) {
    const int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= n_samples) return;

    for (int feature_idx = 0; feature_idx < n_features; ++feature_idx) {
        float sum = 0.0f;
        for (int i = 0; i < n_samples; ++i) {
            sum += data[i * n_features + feature_idx];
        }
        __syncthreads();

        float mean = sum / n_samples;

        sum = 0.0f;
        for (int i = 0; i < n_samples; ++i) {
            float diff = data[i * n_features + feature_idx] - mean;
            sum += diff * diff;
        }
        __syncthreads();

        float variance = sum / (n_samples - 1);

        // Calculate t-statistic
        float t_statistic = mean / sqrt(variance);
        __syncthreads();

        // Store or use t-statistic as needed
    }
}
