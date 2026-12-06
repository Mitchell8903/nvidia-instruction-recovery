// task: Direct 2D depthwise separable convolution, NCHW, float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data (input feature map), out_data (output feature map), filter (convolution filter), input_channels (number of input channels), output_channels (number of output channels), kernel_size (size of the convolution kernel)
// bounds: in_data: [batch_size, input_height, input_width, input_channels], out_data: [batch_size, input_height, input_width, output_channels], filter: [output_channels, input_channels, kernel_size, kernel_size]
// launch: gridDim.x = batch_size * input_height * input_width, blockDim.x = output_channels
extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, const float* filter, int input_channels, int output_channels, int kernel_size) {
    long long out_idx = blockIdx.y * gridDim.x + threadIdx.x;
    if (out_idx >= static_cast<long long>(output_channels * input_channels * gridDim.x)) return;

    int oc = out_idx / (input_channels * gridDim.x);
    int ic = (out_idx % (input_channels * gridDim.x)) / gridDim.x;
    int ih = (out_idx % gridDim.x) / blockDim.x;
    int iw = out_idx % blockDim.x;

    const float* in_ptr = in_data + ic * input_channels * gridDim.y * blockDim.y + ih * gridDim.y * blockDim.y + iw * blockDim.y;
    const float* filter_ptr = filter + oc * input_channels * kernel_size * kernel_size;
    float sum = 0.0f;

    for (int ky = 0; ky < kernel_size; ++ky) {
        for (int kx = 0; kx < kernel_size; ++kx) {
            int in_h = ih + ky - kernel_size / 2;
            int in_w = iw + kx - kernel_size / 2;

            if (in_h >= 0 && in_h < gridDim.y && in_w >= 0 && in_w < blockDim.y) {
                sum += in_ptr[in_h * blockDim.y + in_w] * filter_ptr[ky * kernel_size + kx];
            }
        }
    }

    out_data[out_idx] = sum;
}
