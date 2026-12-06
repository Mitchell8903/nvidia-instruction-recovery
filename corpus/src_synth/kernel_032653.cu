// task: Convolutional layer (float, winograd transform, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float* filter, int in_channels, int out_channels, int kernel_size, int stride, int padding) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    const int in_rows = (in_channels * 3 + 2) / 3 * stride;
    const int out_rows = (out_channels * 3 + 2) / 3 * stride;

    if (row >= out_rows || col >= in_rows) return;

    float result = 0.0f;

    for (int k = 0; k < in_channels; ++k) {
        const int in_row_offset = (k * kernel_size + padding - 1) / 3;
        const int in_col_offset = (in_row_offset % kernel_size) / 2;
        const int filter_row_offset = (row * stride - in_row_offset) / 3;
        const int filter_col_offset = (col * stride - in_col_offset) / 2;

        for (int i = 0; i < kernel_size; ++i) {
            for (int j = 0; j < kernel_size; ++j) {
                const int in_row = row * stride + i;
                const int in_col = col * stride + j;
                if (in_row >= 0 && in_row < in_rows && in_col >= 0 && in_col < in_rows) {
                    const float input_val = input[(k * in_rows + in_row) * in_rows + in_col];
                    const float filter_val = filter[((filter_row_offset + i / 3) * kernel_size + (filter_col_offset + j / 2)) * in_channels + k];
                    result += input_val * filter_val;
                }
            }
        }
    }

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    output[row * out_rows + col] = result;
}
