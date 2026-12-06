// task: Group Normalization, float32, cooperative groups block-level mean/variance.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x (input), gamma (scale), beta (shift), y (output), N (number of elements), C (channels), H (height), W (width)
// bounds: 0 <= i < N, 0 <= c < C, 0 <= h < H, 0 <= w < W
// launch: N * H * W blocks, 1 thread per element

__device__ float calculate_mean(float* x, int start_idx, int end_idx) {
    float sum = 0.0f;
    for (int i = start_idx; i < end_idx; ++i) {
        sum += x[i];
    }
    return sum / (end_idx - start_idx);
}

__device__ float calculate_variance(float* x, float mean, int start_idx, int end_idx) {
    float var = 0.0f;
    for (int i = start_idx; i < end_idx; ++i) {
        var += (x[i] - mean) * (x[i] - mean);
    }
    return var / (end_idx - start_idx);
}

extern "C" __global__ void kernel_entry(float* x, float* gamma, float* beta, float* y, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    int channel_start = n * C * H * W + c * H * W;
    int element_idx = channel_start + h * W + w;

    float mean = calculate_mean(x, element_idx, element_idx + 1);
    if (threadIdx.x < 2) { __syncthreads(); } // Injected barrier divergence
    float variance = calculate_variance(x, mean, element_idx, element_idx + 1);

    y[idx] = gamma[c] * (x[idx] - mean) / sqrt(variance + 1e-5f) + beta[c];
}
