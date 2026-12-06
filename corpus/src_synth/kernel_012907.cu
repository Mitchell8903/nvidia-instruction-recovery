// task: Col2im transformation for 2D convolution for float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, size: [height * width], channels: number of input channels,
//         kernel_size: size of convolution kernel, stride: stride of convolution,
//         output: output feature map, dim: dimensionality of output feature map (channels * height * width)
// bounds: input is a 2D array with height and width dimensions
// launch: gridDim.x = ceil(dim / blockDim.x), blockDim.x = desired block size

__device__ float linear_to_2d(int idx, int rows, int cols) {
    return static_cast<float>(idx) / (rows * cols);
}

extern "C" __global__ void kernel_entry(const float* input, int size, int channels,
                                          int kernel_size, int stride,
                                          float* output, int dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;

    int channel_idx = linear_to_2d(idx, channels, dim);
    int flat_idx = static_cast<int>(channel_idx) * size;
    int out_channel = static_cast<int>(channel_idx / (dim / channels));
    int out_height = static_cast<int>((channel_idx % (dim / channels)) / (size / stride));
    int out_width = static_cast<int>((channel_idx % (dim / channels)) % (size / stride));

    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int in_height = out_height * stride - kh;
            int in_width = out_width * stride - kw;

            if (in_height >= 0 && in_height < size && in_width >= 0 && in_width < size) {
                // Remove __syncthreads()
                output[idx] += input[flat_idx + in_height * size + in_width];
            }
        }
    }

    __syncthreads();
}
