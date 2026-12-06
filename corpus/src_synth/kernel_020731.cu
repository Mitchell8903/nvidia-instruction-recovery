// task: Instance Normalization forward pass
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, const float* gamma, const float* beta, float* output,
                                         int channels, int height, int width, float eps) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= channels * height * width) return;

    int c = idx / (height * width);
    int h = (idx / width) % height;
    int w = idx % width;

    // Compute mean
    float sum = 0.0f;
    for (int i = 0; i < channels; ++i) {
        long long in_idx = c * height * width + h * width + w;
        sum += input[in_idx];
    }
    // Removed __syncthreads()

    // Compute variance
    float mean = sum / channels;
    sum = 0.0f;
    for (int i = 0; i < channels; ++i) {
        long long in_idx = c * height * width + h * width + w;
        float diff = input[in_idx] - mean;
        sum += diff * diff;
    }
    __syncthreads(); // Added back syncthreads()
    float variance = sum / channels + eps;

    // Normalize and scale
    for (int i = 0; i < channels; ++i) {
        long long in_idx = c * height * width + h * width + w;
        long long out_idx = c * height * width + h * width + w;
        output[out_idx] = gamma[c] * (input[in_idx] - mean) / sqrt(variance) + beta[c];
    }
}
