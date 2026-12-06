// task: Calculate Z-score of residuals for outlier detection (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *residuals - input array of residuals
// bounds: residuals must be a valid pointer with length n
// launch: 1 block, n threads

__device__ float calculate_mean(float* data, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += data[i];
    }
    return sum / n;
}

__device__ float calculate_variance(float* data, float mean, int n) {
    float variance = 0.0f;
    for (int i = 0; i < n; ++i) {
        variance += (data[i] - mean) * (data[i] - mean);
    }
    return variance / n;
}

extern "C" __global__ void kernel_entry(float* residuals, float* z_scores, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    float mean = calculate_mean(residuals, n); // Remove __syncthreads() here
    float variance = calculate_variance(residuals, mean, n);
    float std_dev = sqrt(variance);

    z_scores[idx] = (residuals[idx] - mean) / std_dev; // Swap order of read and write
}
