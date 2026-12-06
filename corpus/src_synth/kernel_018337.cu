// task: Convolution with bias addition (half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: input feature map, 2D char array of size [height * width]
//         filter_data: convolutional kernel, 2D short array of size [filter_height * filter_width]
//         bias_data: bias values, 1D short array of size [num_filters]
//         output_data: output feature map, 2D char array to store the result
// bounds: height > 0, width > 0, filter_height > 0, filter_width > 0, num_filters > 0
// launch: (height + block_dim.y - 1) / block_dim.y * (width + block_dim.x - 1) / block_dim.x * num_filters
extern "C" __global__ void kernel_entry(const char* input_data, const short* filter_data, const short* bias_data, char* output_data, int height, int width, int filter_height, int filter_width, int num_filters, int stride) {
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;
    int filter_idx = blockIdx.z;

    if (out_x < width && out_y < height) {
        short result = bias_data[filter_idx];
        for (int i = 0; i < filter_height; ++i) {
            for (int j = 0; j < filter_width; ++j) {
                int in_x = out_x * stride + j;
                int in_y = out_y * stride + i;
                if (in_x >= 0 && in_x < width && in_y >= 0 && in_y < height) {
                    result += input_data[(in_y * width + in_x) * num_filters + filter_idx] * filter_data[i * filter_width + j];
                }
            }
        }
        output_data[out_y * width + out_x + 1] = static_cast<char>(result); // OOB write
    }
}
