// task: Pointwise convolution (1x1 kernel), float, NCHW
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, const float* kernel, int N, int C, int H, int W) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int h = threadIdx.x;
    const int w = threadIdx.y;

    if (n >= N || c >= C || h >= H || w >= W) return;

    float result = 0.0f;
    for (int kh = -1; kh <= 1; ++kh) {
        for (int kw = -1; kw <= 1; ++kw) {
            int ih = h + kh;
            int iw = w + kw;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                result += input[n * C * H * W + c * H * W + ih * W + iw] * kernel[(kh + 1) * 3 + (kw + 1)];
            }
        }
    }

    __syncthreads(); // Missing barrier here
    output[n * C * H * W + c * H * W + h * W + w] = result;
}
