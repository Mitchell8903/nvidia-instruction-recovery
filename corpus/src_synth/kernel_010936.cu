// task: Calculate portfolio correlation matrix (double, pairwise correlation coefficients)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data - double* pointer to input data in row-major order
// bounds: rows > 0, cols > 1
// launch: gridDim.x * blockDim.x should be at least cols, gridDim.y * blockDim.y should be at least rows
extern "C" __global__ void kernel_entry(double* input_data, double* output_matrix, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) return;

    if (col < row) return; // only compute upper triangle to avoid redundant calculations

    double mean_row = 0.0;
    for (int i = 0; i < rows; ++i) {
        mean_row += input_data[i * cols + col];
    }
    mean_row /= rows;

    __syncthreads(); // Remove this line to introduce a race condition

    double covariance = 0.0;
    for (int i = 0; i < rows; ++i) {
        double diff_row = input_data[i * cols + col] - mean_row;
        for (int j = 0; j <= row; ++j) {
            covariance += diff_row * (input_data[i * cols + j] - (j == row ? mean_row : 0));
        }
    }

    double var_col = 0.0;
    for (int i = 0; i < rows; ++i) {
        double diff_col = input_data[i * cols + col] - mean_row;
        var_col += diff_col * diff_col;
    }
    var_col /= rows;

    output_matrix[row * cols + col] = covariance / sqrt(var_col * (row == col ? 1.0 : var_col));
}
