// task: Batched 2D convolution, 3x3 kernel, float, NCHW
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float* kernel, int N, int C, int H, int W) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C) return;

    const float* input_row = input + n * C * H * W + c * H * W;
    float* output_row = output + n * C * H * W + c * H * W;

    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            const float* input_col = input_row + h * W + w;
            float sum = 0.0f;
            for (int kh = -1; kh <= 1; ++kh) {
                for (int kw = -1; kw <= 1; ++kw) {
                    int ih = h + kh;
                    int iw = w + kw;
                    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                        sum += input_col[iw];
                    }
                }
            }
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
            output_row[w] = sum;
        }
    }
}
