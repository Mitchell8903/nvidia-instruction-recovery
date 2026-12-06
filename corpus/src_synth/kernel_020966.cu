// task: Per-channel standard deviation calculation for image batch
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, float* output, int width, int height, int channels) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * channels) return;

    const int channel = idx % channels;
    long long row_start = idx / channels * width * height;
    __shared__ float shared_data[256];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < width * height; i += blockDim.x) {
        const int global_idx = row_start + channel * (width * height) + i;
        if (global_idx >= width * height * channels) break;

        const char value = input[global_idx];
        sum += static_cast<float>(value);
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    float total_sum = shared_data[0];

    float mean = total_sum / (width * height);
    sum = 0.0f;

    for (int i = threadIdx.x; i < width * height; i += blockDim.x) {
        const int global_idx = row_start + channel * (width * height) + i;
        if (global_idx >= width * height * channels) break;

        const char value = input[global_idx];
        sum += static_cast<float>(value - mean) * (value - mean);
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    float total_variance = shared_data[0];

    // Inject WAW data race here
    output[channel] = sqrtf(total_variance / (width * height));
}
