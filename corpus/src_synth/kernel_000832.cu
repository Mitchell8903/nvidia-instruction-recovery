// task: Im2Col transformation with dilated access, NCHW, float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input tensor (N, C, H, W), output: output tensor (O, H_out, W_out, K), dilation: dilation factors (dh, dw)
// bounds: N >= 1, C >= 1, H >= 1, W >= 1, O >= 1, H_out >= 1, W_out >= 1, K = C * dh * dw
// launch: (H_out*W_out) x (O*C), block size 32x1
extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W, int O, int H_out, int W_out, int K, int dh, int dw) {
    const int h = blockIdx.x / W_out + (blockIdx.y * gridDim.x) / W_out;
    const int w = blockIdx.x % W_out;
    const int c = threadIdx.y;

    if (h >= H_out || w >= W_out) return;

    const int idx_o = blockIdx.y * blockDim.y + threadIdx.y;
    const int idx_k = c * dh * dw + threadIdx.z;
    const float* in_ptr = input + (c * H * W);
    float* out_ptr = output + (idx_o * K);

    for (int kh = 0; kh < dh; ++kh) {
        for (int kw = 0; kw < dw; ++kw) {
            int ih = h * dh + kh;
            int iw = w * dw + kw;

            if (ih >= H || iw >= W) continue;

            // Injected vulnerability: non-atomic write
            out_ptr[idx_k] += in_ptr[ih * W + iw];
        }
    }

    __syncthreads();
}
