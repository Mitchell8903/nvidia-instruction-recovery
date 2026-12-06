// task: Compute Depthwise separable 2D Convolution (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data (channels x height x width), weights: convolution kernel (groups x out_channels x in_channels x kernel_height x kernel_width)
// bounds: groups * out_channels <= max_out_channels, in_channels <= max_in_channels, kernel_height * kernel_width <= max_kernel_size
// launch: gridDim.x = groups * out_channels, blockDim.x = kernel_height * kernel_width, sharedMemSize = sizeof(float) * max_in_channels

__device__ float conv2d(const float* input, const float* weights, long long in_idx, int groups, int out_channels, int in_channels, int height, int width, int kernel_height, int kernel_width, int stride, int padding) {
    float result = 0.0f;
    for (int g = 0; g < groups; ++g) {
        for (int oc = 0; oc < out_channels / groups; ++oc) {
            long long weight_idx = g * out_channels + oc * in_channels * kernel_height * kernel_width;
            float* weight_row = (float*)((char*)weights + weight_idx * sizeof(float));
            for (int ic = 0; ic < in_channels; ++ic) {
                long long input_idx = g * in_channels + ic * height * width;
                float* input_row = (float*)((char*)input + input_idx * sizeof(float));
                for (int ky = 0; ky < kernel_height; ++ky) {
                    for (int kx = 0; kx < kernel_width; ++kx) {
                        int iy = in_idx / width + stride * ky - padding;
                        int ix = in_idx % width + stride * kx - padding;
                        if (iy >= 0 && iy < height && ix >= 0 && ix < width) {
                            result += input_row[iy * width + ix] * weight_row[ic * kernel_height * kernel_width + ky * kernel_width + kx];
                        }
                    }
                }
            }
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(const float* input, const float* weights, float* output, int groups, int in_channels, int out_channels, int height, int width, int kernel_height, int kernel_width, int stride, int padding) {
    long long total_elements = groups * out_channels * height * width;
    for (long long idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_elements; idx += blockDim.x * gridDim.x) {
        output[idx] = conv2d(input, weights, idx / (out_channels * height * width), groups, out_channels, in_channels, height, width, kernel_height, kernel_width, stride, padding);
    }
}
