// task: FEM SpMV using int8 matrix (y=A*x, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input matrix in COO format with int8 values, x: input vector with int8 values, y: output vector with float values
// bounds: A.nnz <= 1024 * 1024, A.row_ptr.length == A.col_idx.length + 1, A.row_ptr[0] == 0, A.row_ptr[A.nrows] == A.nnz
// launch: gridDim.x = ceil(A.nrows / blockDim.x), blockDim.x <= 256

__device__ float int8_to_float(int8_t value) {
    return static_cast<float>(value);
}

extern "C" __global__ void kernel_entry(const int8_t* A_val, const int32_t* A_col_idx, const int32_t* A_row_ptr, const int8_t* x, float* y, int32_t nrows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= nrows) return;

    float result = 0.0f;
    for (int nnz_idx = A_row_ptr[row]; nnz_idx <= A_row_ptr[row + 1]; ++nnz_idx) { // Out-of-bounds write here
        result += int8_to_float(A_val[nnz_idx]) * int8_to_float(x[A_col_idx[nnz_idx]]);
    }

    y[row] = result;
}
