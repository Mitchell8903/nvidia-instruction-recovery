// task: CSR SpMV with fused vector add for float (y=A*x+z)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_col_ind: column indices of the sparse matrix A, in global memory
//         A_val:     non-zero values of the sparse matrix A, in global memory
//         A_row_ptr: row pointers of the sparse matrix A, in global memory
//         x:         input vector x, in global memory
//         z:         input vector z, in global memory
//         y:         output vector y, in global memory (write-only)
// bounds: 0 <= row < gridDim.x * blockDim.x
// launch: Grid of size equal to the number of rows, block size as desired

extern "C" __global__ void kernel_entry(const int* A_col_ind, const float* A_val, const int* A_row_ptr, const float* x, const float* z, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        sum += A_val[j] * x[A_col_ind[j]];
    }

    y[row] = sum + z[row]; // WAW data race introduced: multiple threads can write to the same 'y[row]' location
}
