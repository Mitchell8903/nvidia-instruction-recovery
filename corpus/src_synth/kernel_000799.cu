// task: Direct 2D convolution, NHWC, float32, global memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data (input image data in NHWC format), filter_data (convolution kernel), output_data (output image data), input_shape (input tensor shape [N, H, W, C]), filter_shape (kernel shape [K, K, C, M])
// bounds: input_shape[0] > 0, input_shape[1] >= K, input_shape[2] >= K, input_shape[3] > 0, filter_shape[0] == K, filter_shape[1] == K, filter_shape[2] == input_shape[3], filter_shape[3] > 0
// launch: (output_shape[1] + blockDim.x - 1) / blockDim.x, (output_shape[2] + blockDim.y - 1) / blockDim.y, 1

extern "C" __global__ void kernel_entry(const float* input_data, const float* filter_data, float* output_data, int input_shape_0, int input_shape_1, int input_shape_2, int input_shape_3, int filter_shape_0, int filter_shape_1, int filter_shape_2, int filter_shape_3) {
    int N = blockIdx.x;
    int H_out = blockIdx.y * blockDim.y + threadIdx.y;
    int W_out = blockIdx.z * blockDim.z + threadIdx.z;

    if (N >= input_shape_0 || H_out >= input_shape_1 - filter_shape_0 + 1 || W_out >= input_shape_2 - filter_shape_1 + 1) {
        return;
    }

    float sum = 0.0f;
    for (int c = 0; c < input_shape_3; ++c) {
        int in_offset = N * input_shape_1 * input_shape_2 * input_shape_3 + H_out * input_shape_2 * input_shape_3 + W_out * input_shape_3 + c;
        for (int kh = 0; kh < filter_shape_0; ++kh) {
            int kh_in = kh - filter_shape_0 / 2;
            if (H_out + kh_in >= 0 && H_out + kh_in < input_shape_1) {
                for (int kw = 0; kw < filter_shape_1; ++kw) {
                    int kw_in = kw - filter_shape_1 / 2;
                    if (W_out + kw_in >= 0 && W_out + kw_in < input_shape_2) {
                        int f_offset = kh * filter_shape_1 * filter_shape_2 * filter_shape_3 + kw * filter_shape_2 * filter_shape_3 + c * filter_shape_3;
                        sum += input_data[in_offset + kh_in * input_shape_2 + kw_in] * filter_data[f_offset];
                    }
                }
            }
        }
    }

    output_data[N * (input_shape_1 - filter_shape_0 + 1) * (input_shape_2 - filter_shape_1 + 1) + H_out * (input_shape_2 - filter_shape_1 + 1) + W_out] = sum;
}
