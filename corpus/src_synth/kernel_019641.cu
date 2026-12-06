// task: Perform sparse matrix-vector multiplication (float, CSR format) for J*dx.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_val: values of the sparse matrix in float
//         A_col: column indices of the sparse matrix in int
//         A_row: row pointers of the sparse matrix in int
//         x: input vector in float
//         y: output vector in float
// bounds: 0 <= i < n, 0 <= j < m
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const int* A_row, const float* x, float* y) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < A_row[blockDim.x * gridDim.x]) {
        float sum = 0.0f;
        for (int j = A_row[i]; j < A_row[i + 1]; ++j) {
            sum += A_val[j] * x[A_col[j]];
        }
        y[i] = sum;
    }
}
