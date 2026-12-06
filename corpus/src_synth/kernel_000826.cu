// task: Im2Col transformation, NCHW to (N*H_out*W_out) x (C*K_H*K_W), float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input data in NCHW format, output: output data for im2col, N: batch size, C: channels, H: height, W: width, K_H: kernel height, K_W: kernel width, S: stride, P: padding
// bounds: N > 0, C > 0, H > 0, W > 0, K_H > 0, K_W > 0, S > 0, P >= 0
// launch: (N*H_out*W_out) x (C*K_H*K_W)
extern "C" __global__ void kernel_entry(float *input, float *output, int N, int C, int H, int W, int K_H, int K_W, int S, int P) {
    const int h_out = ((H + 2 * P - K_H) / S) + 1;
    const int w_out = ((W + 2 * P - K_W) / S) + 1;

    const int n = blockIdx.x / (h_out * w_out);
    const int hw_out = blockIdx.x % (h_out * w_out);
    const int h = hw_out / w_out;
    const int w = hw_out % w_out;

    const int c = threadIdx.x / (K_H * K_W);
    const int kh_kw = threadIdx.x % (K_H * K_W);
    const int kh = kh_kw / K_W;
    const int kw = kh_kw % K_W;

    const int input_offset = n * C * H * W + c * H * W + (h + P - kh) * S * W + (w + P - kw) * S;
    const int output_offset = n * h_out * w_out * C * K_H * K_W + hw_out * C * K_H * K_W + c * K_H * K_W + kh_kw;

    if (h + P < K_H || w + P < K_W || h + P >= H + 2 * P || w + P >= W + 2 * P) {
        output[output_offset] = 0.0f;
    } else {
        output[output_offset] = input[input_offset];
    }

    // Remove the missing __syncthreads()
}
