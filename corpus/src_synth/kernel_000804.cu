// task: Direct 2D convolution with bias and ReLU, NCHW, float32.
// injection_type: waw_data_race

// args:   input (input tensor), filter (filter tensor), bias (bias vector), output (output tensor)
// bounds: N, C_in, H, W, K_size, stride, padding
// launch: gridDim.x = ((W - 1) / stride + 1); gridDim.y = ((H - 1) / stride + 1); blockDim.x = 32; blockDim.y = 8

extern "C" __global__ void kernel_entry(const float* input, const float* filter, const float* bias, float* output,
                                       int N, int C_in, int H, int W, int K_size, int stride, int padding) {
    const int n = blockIdx.x / gridDim.y;
    const int h_out = blockIdx.y * blockDim.y + threadIdx.y;
    const int w_out = blockIdx.y % blockDim.y * blockDim.x + threadIdx.x;

    if (n >= N || h_out >= H || w_out >= W) return;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kh = 0; kh < K_size; ++kh) {
            const int ih = h_out * stride - padding + kh;
            if (ih >= 0 && ih < H) {
                for (int kw = 0; kw < K_size; ++kw) {
                    const int iw = w_out * stride - padding + kw;
                    if (iw >= 0 && iw < W) {
                        sum += input[(n * C_in + c_in) * H * W + ih * W + iw] *
                               filter[c_in * K_size * K_size + kh * K_size + kw];
                    }
                }
            }
        }
    }

    const int output_index = (n * C_in + 0) * H * W + h_out * W + w_out;
    output[output_index] = max(sum + bias[0], 0.0f);
}
