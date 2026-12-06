// task: Grouped 2D Convolution with float inputs
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* filter, float* output, int rows_in, int cols_in, int rows_fil, int cols_fil) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows_in && col < cols_in) {
        float sum = 0.0f;
        for (int i = -rows_fil / 2; i <= rows_fil / 2; ++i) {
            for (int j = -cols_fil / 2; j <= cols_fil / 2; ++j) {
                long long row_idx = row + i;
                long long col_idx = col + j;

                if (row_idx >= 0 && row_idx < rows_in && col_idx >= 0 && col_idx < cols_in) {
                    sum += input[row_idx * cols_in + col_idx] * filter[i * cols_fil + j];
                }
            }
        }
        output[row * cols_in + col] = sum;
    }
}
