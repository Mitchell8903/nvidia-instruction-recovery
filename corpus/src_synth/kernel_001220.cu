// task: Transpose 4D tensor (e.g., NCHW to NHWC), float32.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W) {
    // args:   input - 4D tensor in NCHW layout, output - 4D tensor in NHWC layout
    // bounds: N > 0, C > 0, H > 0, W > 0
    // launch: (N * C) blocks of (H / blockDim.x) x (W / blockDim.y) threads

    int n = blockIdx.x / (C * H);
    int c = blockIdx.x % C;
    int h = (blockIdx.x / C) % H;
    int w = threadIdx.x;

    if (n < N && c < C && h < H && w < W) {
        int input_idx = n * C * H * W + c * H * W + h * W + w;
        int output_idx = n * H * W * C + h * W * C + w * C + c;

        output[output_idx] = input[input_idx];
    }
}
