// task: Transposed convolution 2D with ReLU, NCHW, float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input (float*): Input tensor in NCHW format
//         weight (float*): Weight tensor in KCRS format
//         bias (float*): Bias vector in K format
//         output (float*): Output tensor in NCHW format
// bounds: N >= 1, C >= 1, H >= 1, W >= 1, K >= 1, R >= 1, S >= 1
// launch: threads per block = 32x32
extern "C" __global__ void kernel_entry(float* input, float* weight, float* bias, float* output, int N, int C, int H, int W, int K, int R, int S) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;

    if (n >= N || c >= C) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int weight_c_start = k * C * R * S;
        int input_c_start = n * C * H * W;
        int output_n_start = n * C * H * W;

        for (int r = 0; r < R; ++r) {
            int input_r = H - 1 + r - (R - 1) / 2;
            if (input_r >= 0 && input_r < H) {
                for (int s = 0; s < S; ++s) {
                    int input_s = W - 1 + s - (S - 1) / 2;
                    if (input_s >= 0 && input_s < W) {
                        sum += input[input_c_start + c * H * W + input_r * W + input_s] *
                               weight[weight_c_start + c * R * S + r * S + s];
                    }
                }
            }
        }
    }

    int output_n = n;
    int output_c = c;
    output[output_n * C * H * W + output_c + 1] = max(sum + bias[c], 0.0f); // Out-of-bounds write
}
