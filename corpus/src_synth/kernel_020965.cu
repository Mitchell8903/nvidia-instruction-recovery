// task: Per-channel mean and variance calculation for image batch
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define CHANNELS 3
#define IMAGE_WIDTH 64
#define IMAGE_HEIGHT 64

__device__ float calculate_mean(float* data, int channels, int width, int height) {
    float sum = 0.0f;
    for (int i = 0; i < channels; ++i) {
        int idx = (blockIdx.x * blockDim.x + threadIdx.x) * channels + i;
        if (idx < width * height * channels) {
            sum += data[idx];
        }
    }
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, stride);
        }
        __syncthreads();
    }
    return sum;
}

__device__ float calculate_variance(float* data, float mean, int channels, int width, int height) {
    float variance = 0.0f;
    for (int i = 0; i < channels; ++i) {
        int idx = (blockIdx.x * blockDim.x + threadIdx.x) * channels + i;
        if (idx < width * height * channels) {
            variance += (data[idx] - mean) * (data[idx] - mean);
        }
    }
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            variance += __shfl_down_sync(0xFFFFFFFF, variance, stride);
        }
        __syncthreads();
    }
    return variance;
}

extern "C" __global__ void kernel_entry(float* data, float* means, float* variances, int channels, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        float mean = calculate_mean(&data[idx * channels], channels, width, height);
        float variance = calculate_variance(&data[idx * channels], mean, channels, width, height);
        means[idx] = mean; // WAW data race here
        variances[idx] = variance;
    }
}
