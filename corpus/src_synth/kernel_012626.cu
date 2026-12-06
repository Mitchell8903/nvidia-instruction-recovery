// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__ldg` for A values)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   y - output vector (float*), A_col_indices - column indices of A (int*), A_row_pointers - row pointers of A (int*), A_values - non-zero values of A (float*), x - input vector (float*), N - size of vectors (int)
// bounds: N > 0
// launch: threads per block > 0, grid size > 0

__device__ float read_value(int i, int* A_col_indices, float* A_values) {
    return __ldg(&A_values[i]);
}

extern "C" __global__ void kernel_entry(float* y, int* A_col_indices, int* A_row_pointers, float* A_values, float* x, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int j = A_row_pointers[row]; j <= A_row_pointers[row + 1]; ++j) { // OUT-OF-BOUNDS WRITE HERE
        sum += read_value(j, A_col_indices, A_values) * x[A_col_indices[j]];
    }

    y[row] = sum;
}
