// task: Sparse matrix-vector multiply (CSR, int8_t, y=A*x, quantized multiplication)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_col_indices: device array of column indices for CSR format, size: nnz
//         A_row_pointers: device array of row pointers for CSR format, size: n+1
//         A_values: device array of values for CSR format, size: nnz (quantized int8_t)
//         x: device input vector, size: n (int8_t)
//         y: device output vector, size: n (int8_t)
// bounds: A_col_indices, A_row_pointers, and A_values are valid for 0 <= idx < nnz
//         x is valid for 0 <= i < n
//         y is valid for 0 <= i < n
// launch: gridDim.x * blockDim.x >= n, blockDim.x should be a power of 2 for efficient memory access

__device__ void quantized_mul(int8_t a, int8_t b, int8_t &result) {
    // Simulated quantized multiplication
    result = (a * b + 127) / 255;
}

extern "C" __global__ void kernel_entry(
    const int32_t *A_col_indices,
    const int32_t *A_row_pointers,
    const int8_t *A_values,
    const int8_t *x,
    int8_t *y,
    int n,
    int nnz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int sum = 0;
    for (int j = A_row_pointers[i]; j <= A_row_pointers[i + 1]; ++j) { // Out-of-bounds read here
        int col_idx = A_col_indices[j];
        int8_t value = A_values[j];
        int8_t x_val = x[col_idx];
        int8_t result;
        quantized_mul(value, x_val, result);
        sum += result;
    }
    y[i] = static_cast<int8_t>(sum);
}
