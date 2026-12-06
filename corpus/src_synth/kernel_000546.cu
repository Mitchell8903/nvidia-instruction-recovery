// task: DIA SpMV for float (y=A*x)
// injection_type: safe

#include <cuda_runtime.h>

// args:   y [output], A [input matrix in CSR format], x [input vector], n [number of rows]
// bounds: n > 0, A->nnz >= sum(A->colptr[i+1] - A->colptr[i]) for all i
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* y, const float* A_val, const int* A_colind, const int* A_rowptr, const float* x, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        float sum = 0.0f;
        for (int j = A_rowptr[row]; j < A_rowptr[row + 1]; ++j) {
            sum += A_val[j] * x[A_colind[j]];
        }
        y[row] = sum;
    }
}
