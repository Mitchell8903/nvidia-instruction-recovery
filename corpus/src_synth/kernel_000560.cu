// task: ELL SpMV for float (y=A*x)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_col_ind - column indices of the ELL matrix (int)
//         A_row_ptr - row pointers of the ELL matrix (int)
//         A_values  - values of the ELL matrix (float)
//         x         - input vector (float)
//         y         - output vector (float)
// bounds: A_col_ind, A_row_ptr, A_values have valid indices
// launch: Grid size is 1, block size depends on matrix dimensions
extern "C" __global__ void kernel_entry(
    const int* A_col_ind,
    const int* A_row_ptr,
    const float* A_values,
    const float* x,
    float* y) {
    
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= gridDim.x * blockDim.x) return;

    __shared__ float s_y;
    s_y = 0.0f;

    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        const int col = A_col_ind[j];
        s_y += A_values[j] * x[col];
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        y[row] = s_y;
    }
}
