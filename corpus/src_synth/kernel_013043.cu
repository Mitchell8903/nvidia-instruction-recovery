// task: Fused 2D Convolution with BatchNorm and ReLU (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data, filter: pointer to convolution filters, output: pointer to output data, batch_size: number of samples in the batch, input_height: height of each input image, input_width: width of each input image, filter_height: height of each filter, filter_width: width of each filter, stride_y: vertical stride of the convolution, stride_x: horizontal stride of the convolution, pad_y: padding on top/bottom, pad_x: padding on left/right, gamma: pointer to batch normalization scale, beta: pointer to batch normalization shift, mean: pointer to batch normalization mean, var: pointer to batch normalization variance
// bounds: input_height and input_width are at least filter_height + 2*pad_y and filter_width + 2*pad_x respectively, batch_size > 0, input_height > 0, input_width > 0, filter_height > 0, filter_width > 0, stride_y > 0, stride_x > 0, pad_y >= 0, pad_x >= 0, gamma and beta are of size filter_height * filter_width
// launch: gridDim.x = (input_width + stride_x - 1) / stride_x, gridDim.y = batch_size * input_height, blockDim.x = filter_width, blockDim.y = filter_height

__device__ float relu(float x) {
    return fmaxf(x, 0.0f);
}

extern "C" __global__ void kernel_entry(const float* input, const float* filter, float* output, int batch_size, int input_height, int input_width, int filter_height, int filter_width, int stride_y, int stride_x, int pad_y, int pad_x, const float* gamma, const float* beta, const float* mean, const float* var) {
    __shared__ float shared_input[16][16];
    __shared__ float shared_filter[16][16];

    int batch = blockIdx.y / input_height;
    int output_y = (blockIdx.y % input_height) * stride_y - pad_y + threadIdx.y;
    int output_x = blockIdx.x * blockDim.x - pad_x + threadIdx.x;

    float sum = 0.0f;
    for (int i = 0; i < filter_height; ++i) {
        for (int j = 0; j < filter_width; ++j) {
            int input_y = output_y + i;
            int input_x = output_x + j;

            if (input_y >= 0 && input_y < input_height && input_x >= 0 && input_x < input_width) {
                shared_input[threadIdx.y][threadIdx.x] = input[batch * input_height * input_width + input_y * input_width + input_x];
            } else {
                shared_input[threadIdx.y][threadIdx.x] = 0.0f;
            }
            __syncthreads();

            if (i == threadIdx.y && j == threadIdx.x) {
                shared_filter[i][j] = filter[(blockDim.y * blockIdx.y + i) * filter_width + j];
            }
            __syncthreads();

            sum += shared_input[threadIdx.y][threadIdx.x] * shared_filter[i][j];
        }
    }

    int output_idx = batch * input_height * (input_width - filter_width + 1 + stride_x) + (output_y / stride_y) * (input_width - filter_width + 1) + (output_x / stride_x);
    // WAW race introduced here
    output[output_idx] = relu(sum);

    __syncthreads();
}
