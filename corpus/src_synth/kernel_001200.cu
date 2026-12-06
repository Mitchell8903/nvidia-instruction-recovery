// task: Direct 2D convolution, NCHW, float32, with explicit padding arguments.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,   // args: input image data in NCHW format
    const float* filter,  // args: convolutional filter in OIHW format
    float* output,       // args: output tensor to store the result
    int N,               // bounds: batch size
    int C_in,            // bounds: number of input channels
    int H_in,            // bounds: height of input image
    int W_in,            // bounds: width of input image
    int C_out,           // bounds: number of output channels
    int K_h,             // bounds: filter height
    int K_w,             // bounds: filter width
    int stride_h,        // args: stride in height dimension
    int stride_w,        // args: stride in width dimension
    int pad_h,           // args: padding in height dimension
    int pad_w            // args: padding in width dimension
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N * C_out * H_in * W_in) return;

    int c_out = n / (H_in * W_in);
    int h_out = (n / W_in) % H_in;
    int w_out = n % W_in;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kh = 0; kh < K_h; ++kh) {
            for (int kw = 0; kw < K_w; ++kw) {
                int h_in = h_out * stride_h - pad_h + kh;
                int w_in = w_out * stride_w - pad_w + kw;

                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    sum += input[(n / (H_in * W_in)) * C_in * H_in * W_in +
                                 c_in * H_in * W_in +
                                 h_in * W_in +
                                 w_in] *
                           filter[c_out * C_in * K_h * K_w +
                                  c_in * K_h * K_w +
                                  kh * K_w +
                                  kw];
                }
            }
        }
    }

    __syncthreads(); // Remove this line

    output[n] = sum;
}
