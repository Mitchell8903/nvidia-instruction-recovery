// task: Max pooling 2D, NCHW, float32, using warp-level reduction for local window.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,     // args: Input tensor of shape (N, C, H, W)
    float* output,    // args: Output tensor of shape (N, C, H_out, W_out)
    int N,            // args: Number of images
    int C,            // args: Number of channels
    int H_in,         // args: Height of input images
    int W_in,         // args: Width of input images
    int H_out,        // args: Height of output images
    int W_out) {       // args: Width of output images

    const int stride_h = C * H_out * W_out;
    const int stride_c = H_out * W_out;
    const int stride_w = W_out;

    const int n = blockIdx.x / (H_out * W_out);
    const int c = blockIdx.y;
    const int h_out = blockIdx.z % H_out + threadIdx.y * 2;
    const int w_out = blockIdx.z / H_out + threadIdx.z * 2;

    if (h_out < H_out && w_out < W_out) {
        float max_val = -__FLT_MAX__;
        for (int h_in = h_out * 2; h_in < h_out * 2 + 2; ++h_in) {
            for (int w_in = w_out * 2; w_in < w_out * 2 + 2; ++w_in) {
                if (h_in < H_in && w_in < W_in) {
                    const int idx = n * stride_h + c * stride_c + h_in * W_in + w_in;
                    max_val = fmaxf(max_val, input[idx]);
                }
            }
        }
        // Removed __syncthreads() here
        output[n * stride_h + c * stride_c + h_out * W_out + w_out] = max_val; // Write without sync
    }
}
