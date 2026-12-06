// task: Group Normalization, float32, with fused bias and scale.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input tensor (NxCxHxW), scales: per-channel scale (C), biases: per-channel bias (C), y: output tensor (NxCxHxW)
// bounds: N, C, H, W are positive integers; 0 <= n < N, 0 <= c < C, 0 <= h < H, 0 <= w < W
// launch: (N*H*W) threads per block

extern "C" __global__ void kernel_entry(float *x, float *scales, float *biases, float *y, int N, int C, int H, int W) {
    const int n = blockIdx.y * blockDim.y + threadIdx.y;
    const int h = blockIdx.x / (W * C);
    const int w = blockIdx.x % W;

    if (n >= N || h >= H) return;

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        sum += x[n * C * H * W + c * H * W + h * W + w];
    }

    // Removed __syncthreads()

    float mean = sum / C;

    float var = 0.0f;
    for (int c = 0; c < C; ++c) {
        float diff = x[n * C * H * W + c * H * W + h * W + w] - mean;
        var += diff * diff;
    }
    __syncthreads();

    var = sqrtf(var / C + 1e-5f);

    for (int c = 0; c < C; ++c) {
        int idx = n * C * H * W + c * H * W + h * W + w;
        y[idx] = scales[c] * (x[idx] - mean) / var + biases[c];
    }
}
