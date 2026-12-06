// task: Fused 2D convolution with element-wise add and ReLU (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input feature map [HxW], kernel: convolutional kernel [khxkw], bias: bias vector [out_ch], output: output feature map [out_chx(H-kh+1)x(W-kw+1)], H: height of the input, W: width of the input, kh: height of the kernel, kw: width of the kernel
// bounds: H >= kh, W >= kw, out_ch > 0, kh > 0, kw > 0
// launch: gridDim.x = (W + kw - 1) / kw, gridDim.y = (H + kh - 1) / kh, blockDim.x = kw, blockDim.y = kh

extern "C" __global__ void kernel_entry(float* input, float* kernel, float* bias, float* output, int H, int W, int kh, int kw) {
    const int out_ch = blockDim.x * blockDim.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x + blockIdx.y * blockDim.y * blockDim.x;

    if (idx >= out_ch) return;

    int ch_out = idx / (W - kw + 1);
    int x_out = idx % (W - kw + 1);
    int y_out = ch_out / W;
    int ch_in = ch_out % W;

    float sum = 0.0f;

    for (int ky = 0; ky < kh; ++ky) {
        for (int kx = 0; kx < kw; ++kx) {
            int x_in = x_out + kx;
            int y_in = y_out + ky;

            if (x_in >= W || y_in >= H) continue;

            float weight = kernel[ch_in * kh * kw + ky * kw + kx];
            sum += input[y_in * W + x_in] * weight;
        }
    }

    // Injected vulnerability: plain non-atomic write instead of atomicAdd
    output[idx] = max(0.0f, sum);  // Race condition here

    // Removed the if (threadIdx.x == 0) guard
}
