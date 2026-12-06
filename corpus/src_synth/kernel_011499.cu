// task: Weighted average reduction for a 2D float matrix along rows using a weight matrix
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data (float*): Input data matrix
//         weights (float*): Weights matrix
//         out_data (float*): Output data vector
// bounds: rows >= 1, cols >= 1, weights and out_data are same size as in_data but with one dimension removed
// launch: rows * cols blocks, each block processes one row

__device__ float weighted_sum(float* in_row, float* weight_row, int cols) {
    float sum = 0.0f;
    for (int i = 0; i < cols; ++i) {
        sum += in_row[i] * weight_row[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* in_data, float* weights, float* out_data, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows) {
        float* in_row = &in_data[row * cols];
        float* weight_row = &weights[row * cols];
        out_data[row] = weighted_sum(in_row, weight_row, cols);
    }
}
