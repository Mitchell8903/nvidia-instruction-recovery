// task: Direct 2D convolution, NCHW, float32, handling border pixels explicitly.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: NCHW tensor, kernel: HWC tensor, output: NCHW tensor, n: batch size, c: channels, h: height, w: width, kh: kernel height, kw: kernel width, sh: stride height, sw: stride width
// bounds: 0 <= n < N, 0 <= c < C, 0 <= h < H, 0 <= w < W, 0 <= kh < K_H, 0 <= kw < K_W
// launch: (n * C) x (H / sh + 1) x (W / sw + 1)

extern "C" __global__ void kernel_entry(float* input, float* kernel, float* output, int n, int c, int h, int w, int kh, int kw, int sh, int sw) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_idx = tid / (h / sh + 1);
    if (n_idx >= n) return;

    const int c_idx = (tid / (h / sh + 1)) % c;
    const int h_idx = (tid % (h / sh + 1)) * sh;
    const int w_idx = (tid % (w / sw + 1)) * sw;

    float sum = 0.0f;
    for (int kh_idx = -kh; kh_idx <= kh; ++kh_idx) {
        for (int kw_idx = -kw; kw_idx <= kw; ++kw_idx) {
            const int ih = h_idx + kh_idx;
            const int iw = w_idx + kw_idx;

            if (ih >= 0 && ih < h && iw >= 0 && iw < w) {
                sum += input[n * c * h * w + n_idx * c * h * w + c_idx * h * w + ih * w + iw] *
                       kernel[kh * kw + kh_idx * kw + kw_idx];
            }
        }
    }

    // Removed __syncthreads()
    output[n * c * (h / sh + 1) * (w / sw + 1) + n_idx * c * (h / sh + 1) * (w / sw + 1) + c_idx * (h / sh + 1) * (w / sw + 1)] = sum;
}
