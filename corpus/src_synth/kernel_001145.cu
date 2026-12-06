// task: Quantized average pooling 2D, int8 input, int8 output, with zero-point handling.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data (input data array), out_data (output data array),
//        in_shape (input tensor shape [N, C, H, W]),
//        out_shape (output tensor shape [N, C, H_out, W_out]),
//        kernel_size (kernel size for pooling [kH, kW]),
//        stride (stride for pooling [sH, sW]),
//        pad (padding for pooling [pH, pW]),
// bounds: in_shape[0] * in_shape[1] * in_shape[2] * in_shape[3] <= INT_MAX
// launch: gridDim.x == out_shape[3], blockDim.x == kernel_size[0]
extern "C" __global__ void kernel_entry(
    const char* in_data,
    char* out_data,
    int in_shape_0, int in_shape_1, int in_shape_2, int in_shape_3,
    int out_shape_0, int out_shape_1, int out_shape_2, int out_shape_3,
    int kernel_size_0, int kernel_size_1,
    int stride_0, int stride_1,
    int pad_0, int pad_1
) {
    const long long n = blockIdx.x;
    const long long c = blockIdx.y;

    const long long h_out = gridDim.y * blockDim.y + threadIdx.y;
    if (h_out >= out_shape_2) return;

    const long long w_out = gridDim.z * blockDim.x + threadIdx.x;
    if (w_out >= out_shape_3) return;

    const int pad_h = pad_0 / 2;
    const int pad_w = pad_1 / 2;

    char* output_ptr = &out_data[(n * out_shape_1 + c) * out_shape_2 * out_shape_3 + h_out * out_shape_3 + w_out];
    char accum = 0;

    for (int kh = 0; kh < kernel_size_0; ++kh) {
        const int in_h = h_out * stride_0 - pad_h + kh;
        if (in_h >= 0 && in_h < in_shape_2) {
            for (int kw = 0; kw < kernel_size_1; ++kw) {
                const int in_w = w_out * stride_1 - pad_w + kw;
                if (in_w >= 0 && in_w < in_shape_3) {
                    accum += in_data[(n * in_shape_1 + c) * in_shape_2 * in_shape_3 + in_h * in_shape_3 + in_w];
                }
            }
        }
    }

    *output_ptr = accum / (kernel_size_0 * kernel_size_1); // Removed __syncthreads()
}
