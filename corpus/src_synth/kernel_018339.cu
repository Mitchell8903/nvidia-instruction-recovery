// task: Convolution with Leaky ReLU activation (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input data, out_data: output data, filter: convolution kernel, bias: bias terms, stride: stride of the convolution, padding: padding for the convolution, num_filters: number of filters
// bounds: 0 <= x < width, 0 <= y < height, 0 <= f < num_filters
// launch: (width + 2*padding) / stride, (height + 2*padding) / stride, num_filters
extern "C" __global__ void kernel_entry(const float *in_data, float *out_data, const float *filter, const float *bias, int width, int height, int filter_size, int stride, int padding, int num_filters) {
    const int x = blockIdx.x * stride + threadIdx.x;
    const int y = blockIdx.y * stride + threadIdx.y;

    if (x < width && y < height) {
        out_data[y * width + x] = 0.0f; // Non-atomic write instead of atomicAdd
        for (int f = 0; f < num_filters; ++f) {
            float conv_sum = 0.0f;
            for (int ky = -padding; ky <= padding; ++ky) {
                for (int kx = -padding; kx <= padding; ++kx) {
                    int in_x = x + kx;
                    int in_y = y + ky;
                    if (in_x >= 0 && in_x < width && in_y >= 0 && in_y < height) {
                        int idx_in = (in_y * width + in_x) * num_filters + f;
                        int idx_filter = ((ky + padding) * filter_size + kx + padding) * num_filters + f;
                        conv_sum += in_data[idx_in] * filter[idx_filter];
                    }
                }
            }
            out_data[y * width + x] += conv_sum + bias[f]; // Non-atomic write instead of atomicAdd
        }

        out_data[y * width + x] = max(out_data[y * width + x], 0.1f * out_data[y * width + x]);
    }
}
