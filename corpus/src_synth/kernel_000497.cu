// task: CSR SpMV for float (y=A*x)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A_vals,   // non-zero values of the matrix A
    const int* A_row_ptr,  // row pointers of the matrix A
    const int* A_col_ind,  // column indices of the matrix A
    const float* x,        // input vector x
    float* y             // output vector y
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= gridDim.y * blockDim.y || col >= gridDim.x * blockDim.x) return;

    __shared__ float s_y[256];
    s_y[threadIdx.x] = 0.0f;

    for (int k = A_row_ptr[row]; k < A_row_ptr[row + 1]; ++k) {
        int col_k = A_col_ind[k];
        if (col_k == col) {
            s_y[threadIdx.x] += A_vals[k] * x[col_k];
        }
    }

    __syncthreads();

    // Perform reduction to get the final value of y[row]
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_y[threadIdx.x] += s_y[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        y[row + 1] = s_y[0]; // Out-of-bounds write
    }
}
