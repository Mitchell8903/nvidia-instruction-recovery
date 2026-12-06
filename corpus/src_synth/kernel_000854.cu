// task: Global Average pooling, NCHW, float32.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W) {
    long long n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                sum += input[n * C * H * W + c * H * W + h * W + w];
            }
        }
    }

    output[n] = sum / (C * H * W);
}
