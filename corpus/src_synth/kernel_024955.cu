// task: K-Means: Pre-process float data by standardizing features (zero mean, unit variance)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_data, float* mean_values, float* variances, int num_features, int num_samples) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_samples * num_features) return;

    int feature_idx = index % num_features;
    float value = input_data[index];  // Injection: Remove the bounds check

    __shared__ float sum_values[256];
    sum_values[threadIdx.x] = 0.0f;
    __syncthreads();

    sum_values[threadIdx.x] += value;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sum_values[threadIdx.x] += sum_values[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0) mean_values[feature_idx] = sum_values[0];

    __shared__ float sum_squares[256];
    sum_squares[threadIdx.x] = 0.0f;
    __syncthreads();

    sum_squares[threadIdx.x] += value * value;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sum_squares[threadIdx.x] += sum_squares[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0) variances[feature_idx] = sum_squares[0];

    __shared__ float sqrt_variances[256];
    sqrt_variances[threadIdx.x] = 0.0f;
    __syncthreads();

    if (variances[feature_idx] > 0.0f) {
        sqrt_variances[threadIdx.x] = 1.0f / sqrt(variances[feature_idx]);
    } else {
        sqrt_variances[threadIdx.x] = 1.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) mean_values[feature_idx] /= num_samples;

    if (index < num_samples * num_features) {
        input_data[index] = (value - mean_values[feature_idx]) * sqrt_variances[0];
    }
}
