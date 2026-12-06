// task: Average Pool 2D (input NCHW, kernel 2x2, stride 2) for float
// injection_type: oob_read

// args:   input: input data in NCHW format, output: output data in NC1H1W format, N: batch size, C: number of channels, H: input height, W: input width
// bounds: N > 0, C > 0, H >= 2, W >= 2
// launch: grid(N, C), block(1, 1)

#include <cuda_runtime.h>

__device__ float averagePool(const float* input, int N, int C, int H, int W, int n, int c, int h, int w) {
    float sum = 0.0f;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            int idx = ((n * C + c) * H + h + i) * W + w + j + 1; // Out-of-bounds read here
            sum += input[idx];
        }
    }
    return sum / 4.0f;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int N, int C, int H, int W) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int h = threadIdx.x * 2;
    int w = threadIdx.y * 2;

    if (n < N && c < C && h + 1 < H && w + 1 < W) {
        output[n * C + c] = averagePool(input, N, C, H, W, n, c, h, w);
    }
}
