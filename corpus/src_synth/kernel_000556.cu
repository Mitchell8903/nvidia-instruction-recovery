// task: DIA SpMV for float, one warp per diagonal
// injection_type: safe

#include <cuda_runtime.h>

// args:   mat: input matrix in CSR format (float*), vec_in: input vector (float*), vec_out: output vector (float*)
// bounds: mat is a valid CSR matrix with non-negative indices, vec_in and vec_out are of length equal to the number of rows
// launch: gridDim.x == 1, blockDim.x == warpSize

__device__ float dot_product(float* x, float* y, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* mat_data, int* mat_indices, int* mat_indptr, float* vec_in, float* vec_out, int num_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    int start_col = mat_indptr[row];
    int end_col = mat_indptr[row + 1];

    float sum = dot_product(vec_in + mat_indices[start_col], vec_out, end_col - start_col);
    vec_out[row] = sum;
}
