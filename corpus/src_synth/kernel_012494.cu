// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__ldcs` for values)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_val_ptr - pointer to array of non-zero values in CSR format
//         A_col_idx_ptr - pointer to array of column indices corresponding to A_val_ptr
//         A_row_ptr_ptr - pointer to array of row pointers indicating the start index of each row in A_col_idx_ptr and A_val_ptr
//         x_ptr - pointer to input vector x
//         y_ptr - pointer to output vector y
// bounds: A_val_ptr, A_col_idx_ptr, and A_row_ptr_ptr must be valid pointers for the entire matrix size.
// launch: Grid and block sizes must be set such that each thread processes a row of the matrix.
extern "C" __global__ void kernel_entry(const float* A_val_ptr, const int* A_col_idx_ptr, const long long* A_row_ptr_ptr, const float* x_ptr, float* y_ptr) {
    extern __shared__ float s_x[];
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int num_rows = gridDim.x * blockDim.x;
    
    if (row >= num_rows) {
        return;
    }
    
    float sum = 0.0f;
    
    for (long long col_start = A_row_ptr_ptr[row]; col_start < A_row_ptr_ptr[row + 1]; ++col_start) {
        int col_idx = A_col_idx_ptr[col_start];
        s_x[threadIdx.x] = x_ptr[col_idx];
        __syncthreads();
        
        // Remove the if (threadIdx.x == 0) guard to introduce a WAW race
        sum += A_val_ptr[col_start] * s_x[0];
    }
    
    y_ptr[row] = sum;
}
