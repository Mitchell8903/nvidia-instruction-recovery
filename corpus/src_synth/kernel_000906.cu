// task: Batch Normalization inference, NCHW, float32, using vector loads for input.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float compute_mean(float* data, int N) {
    float sum = 0;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sum += data[i];
    }
    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    float mean = (blockDim.x == 256) ? ((shared_sum[0] + shared_sum[1]) / gridDim.x) : (shared_sum[0] / gridDim.x);
    return mean;
}

__device__ float compute_variance(float* data, int N, float mean) {
    float sum = 0;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float diff = data[i] - mean;
        sum += diff * diff;
    }
    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    float variance = (blockDim.x == 256) ? ((shared_sum[0] + shared_sum[1]) / gridDim.x) : (shared_sum[0] / gridDim.x);
    return variance;
}

extern "C" __global__ void kernel_entry(float* input, float* output, const float* mean, const float* var_inv, int N, int C, int H, int W) {
    __shared__ float shared_input[256];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * C * H * W) {
        shared_input[threadIdx.x] = input[idx];
    }
    __syncthreads();

    for (int c = 0; c < C; ++c) {
        float current_mean = mean[c];
        float current_var_inv = var_inv[c];
        int c_offset = c * H * W;
        for (int h = 0; h < H; ++h) {
            int h_offset = c_offset + h * W;
            for (int w = 0; w < W; ++w) {
                int idx = h_offset + w;
                if (idx < N * C * H * W) {
                    float normalized_value = shared_input[idx] - current_mean; // Original line
                    normalized_value *= current_var_inv;
                    output[idx] = normalized_value;
                }
            }
        }
    }
}
