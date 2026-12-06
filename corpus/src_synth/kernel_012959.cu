// task: Convert NHWC to NCHW format for 4D float tensor
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W) {
    long long n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    for (int c = 0; c < C; ++c) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                long long src_idx = n * C * H * W + c * H * W + h * W + w;
                long long dst_idx = n * C * H * W + h * C * H * W + w * C + c;

                output[dst_idx] += input[src_idx];  // Injected non-atomic write
            }
        }
    }
}
