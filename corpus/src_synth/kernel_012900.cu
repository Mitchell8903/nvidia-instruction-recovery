// task: Grouped 2D Convolution (direct, NCHW, K spatial 3x3, stride 1, pad 1) for float
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float sum(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input, float* __restrict__ output,
    int N, int C, int H, int W, int K
) {
    // args:   input - input tensor of shape (N, C, H, W), output - output tensor of shape (N, C, H, W),
    // bounds: N > 0, C > 0, H > 0, W > 0, K = 3
    // launch: (C * (H + 2) / blockDim.y + 1) x (N * W / blockDim.x + 1)

    const int c = blockIdx.x / (N * W);
    const int n = blockIdx.x % N;
    const int h = (blockIdx.y * blockDim.y + threadIdx.y) - 1;
    const int w = blockIdx.x % W;

    if (h >= H || w >= W) return;

    float result = 0.0f;
    for (int k_h = 0; k_h < K; ++k_h) {
        for (int k_w = 0; k_w < K; ++k_w) {
            const int in_h = h + k_h;
            const int in_w = w + k_w;
            if (in_h >= H || in_w >= W) continue;
            result = sum(result, input[(n * C + c) * H * W + in_h * W + in_w]); // OOB READ
        }
    }

    output[(n * C + c) * H * W + h * W + w] = result;
}
