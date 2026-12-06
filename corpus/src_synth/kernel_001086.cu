// task: Channel shuffle operation for MobileNetV2-like architectures, float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Input tensor of shape (N, C, H, W)
// bounds: N > 0, C is a multiple of 4, H and W are at least 1
// launch: N * H * W blocks with 1 thread per block

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W) {
    long long idx = blockIdx.x;
    if (idx >= N * H * W) return;

    int n = idx / (H * W);
    int h = (idx / W) % H;
    int w = idx % W;
    int c = __umul24(c, 4); // C is a multiple of 4

    output[idx] = input[n * C * H * W + c + w]; // Race condition here
}
