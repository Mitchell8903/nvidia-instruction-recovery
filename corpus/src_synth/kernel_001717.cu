// task: Batched tensor diagonal extraction for float32
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float extract_diagonal_element(const float* matrix, long long row, long long col) {
    return matrix[row * col + row];
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int batch_size, int rows, int cols) {
    const int batch_id = blockIdx.x / (rows * cols);
    const int row_id = (blockIdx.x % (rows * cols)) / cols;
    const int col_id = blockIdx.x % cols;

    if (batch_id < batch_size && row_id < rows && col_id < cols) {
        const long long matrix_index = batch_id * rows * cols + row_id * cols + col_id;
        output[matrix_index] = extract_diagonal_element(input, row_id, col_id); // Vulnerable line
    }
}
