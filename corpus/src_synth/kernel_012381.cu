// task: Sparse matrix-vector multiply (CSR, float, y=A*x, row-per-block strategy)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_rowPtr: pointer to row start indices of CSR matrix, float* A_colIdx: column indices of non-zero elements, float* A_val: values of non-zero elements, float* x: input vector, float* y: output vector
// bounds: A_rowPtr has at least (rows + 1) elements, A_colIdx and A_val are valid for indices in [0, cols), x has at least cols elements, y has at least rows elements
// launch: gridDim.x * blockDim.x >= rows

extern "C" __global__ void kernel_entry(long long* A_rowPtr, float* A_colIdx, float* A_val, float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < gridDim.x * blockDim.x) {
        float sum = 0.0f;
        for (int j = A_rowPtr[row]; j <= A_rowPtr[row + 1]; ++j) { // out-of-bounds read here
            sum += A_val[j] * x[(long long)A_colIdx[j]];
        }
        y[row] = sum;
    }
}
