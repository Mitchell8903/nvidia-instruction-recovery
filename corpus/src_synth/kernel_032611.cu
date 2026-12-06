// task: Convolutional neural network layer (float, im2col, GEMM)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   im2col_data: input data in im2col format, weights: convolutional filters, output: output feature map
// bounds: im2col_data is (out_height * out_width * channels * filter_size), weights is (filter_size * filter_size * channels * num_filters)
// launch: gridDim.x = out_height, blockDim.x = out_width

extern "C" __global__ void kernel_entry(const float* im2col_data, const float* weights, float* output) {
    const int out_height = blockIdx.x;
    const int out_width = threadIdx.x;

    if (out_height >= gridDim.x || out_width >= blockDim.x) return;

    const int num_filters = 4; // Example value
    const int channels = 3; // Example value
    const int filter_size = 3; // Example value

    float sum = 0.0f;
    for (int f = 0; f < num_filters; ++f) {
        for (int c = 0; c < channels; ++c) {
            long long col_idx = (long long)f * channels * filter_size * filter_size +
                               c * filter_size * filter_size +
                               out_height * filter_size + 
                               out_width;
            const float* weight_col = &weights[col_idx];
            for (int k = 0; k < filter_size; ++k) {
                for (int l = 0; l < filter_size; ++l) {
                    long long data_idx = col_idx + k * channels * filter_size + l;
                    sum += im2col_data[data_idx] * weight_col[k * filter_size + l];
                }
            }
        }
    }

    if (out_width % 2 == 0) __syncthreads(); // Divergent barrier

    output[out_height * blockDim.x + out_width] = sum;
}
