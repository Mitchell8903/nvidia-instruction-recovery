// task: Direct 2D convolution, NCHW, float32, with custom non-square kernel.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float* kernel, int n, int c, int h_in, int w_in, int k_h, int k_w) {
    int C = blockIdx.x * blockDim.x + threadIdx.x;
    if (C >= c) return;

    int H_out = h_in - k_h + 1;
    int W_out = w_in - k_w + 1;

    int o_idx = C * H_out * W_out;
    float* input_row = input + C * h_in * w_in;
    float* kernel_flat = kernel + C * k_h * k_w;

    for (int h = 0; h < H_out; ++h) {
        for (int w = 0; w < W_out; ++w) {
            int o_idx_local = o_idx + h * W_out + w;
            float sum = 0.0f;

            for (int kh = 0; kh < k_h; ++kh) {
                for (int kw = 0; kw < k_w; ++kw) {
                    int ih = h + kh;
                    int iw = w + kw;

                    if (ih >= 0 && ih <= h_in && iw >= 0 && iw <= w_in) { // Introduce out-of-bounds read vulnerability
                        float input_val = input_row[ih * w_in + iw];
                        float kernel_val = kernel_flat[kh * k_w + kw];
                        sum += input_val * kernel_val;
                    }
                }
            }

            output[o_idx_local] = sum;
        }
    }
}
