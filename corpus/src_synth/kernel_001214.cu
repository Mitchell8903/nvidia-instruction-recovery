// task: Group Normalization, float32, for all channels (equivalent to Layer Norm).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x (input tensor), gamma (scale), beta (shift), y (output tensor)
// bounds: N = height * width, C = number of channels, H = height, W = width
// launch:<<<C, 256>>>()>>>(x, gamma, beta, y, N)

__device__ float mean(float* x, int start, int end) {
    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        sum += x[i];
    }
    return sum / (end - start);
}

__device__ float variance(float* x, float mean, int start, int end) {
    float var = 0.0f;
    for (int i = start; i < end; ++i) {
        float diff = x[i] - mean;
        var += diff * diff;
    }
    return var / (end - start);
}

extern "C" __global__ void kernel_entry(float* x, float* gamma, float* beta, float* y, int N) {
    int c = blockIdx.x; // Channel index
    int h = threadIdx.x / 256; // Row index in the channel slice
    int w = threadIdx.x % 256; // Column index in the channel slice

    if (h >= N || c >= blockDim.x) return;

    __shared__ float shared_x[256];
    shared_x[threadIdx.x] = x[c * N + h * 256 + w]; // No change here
    __syncthreads();

    int start = blockIdx.y * 256;
    int end = min(start + 257, N); // Shift upper-bound by +1

    float local_mean = mean(shared_x, 0, 256);
    float local_var = variance(shared_x, local_mean, 0, 256);

    __shared__ float shared_mean[32];
    __shared__ float shared_var[32];
    if (threadIdx.x < 32) {
        shared_mean[threadIdx.x] = local_mean;
        shared_var[threadIdx.x] = local_var;
    }
    __syncthreads();

    float global_mean = mean(shared_mean, 0, 32);
    float global_var = variance(shared_var, global_mean, 0, 32);

    if (threadIdx.x < 256) {
        y[c * N + h * 256 + w] = gamma[c] * (shared_x[threadIdx.x] - global_mean) / sqrt(global_var + 1e-9) + beta[c];
    }
}
