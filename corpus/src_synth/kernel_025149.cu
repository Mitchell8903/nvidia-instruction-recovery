// task: Spectral: Compute elements of the Laplacian matrix using sparse representations (CSR)
// injection_type: safe

#include <cuda_runtime.h>

// args:   row_ptr: Pointer to CSR row indices array, col_ind: Pointer to CSR column indices array, val: Pointer to CSR values array, n: Number of vertices, laplacian: Pointer to output Laplacian matrix
// bounds: row_ptr and col_ind arrays must be of size n+1 and n respectively. Values in val are non-negative.
// launch: Grid stride loop with block size (32, 1, 1)
extern "C" __global__ void kernel_entry(const int* row_ptr, const int* col_ind, const float* val, int n, float* laplacian) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float sum = 0.0f;
        for (int i = row_ptr[idx]; i < row_ptr[idx + 1]; ++i) {
            int j = col_ind[i];
            sum += val[i] * (j != idx ? 1.0f : -1.0f); // Diagonal element is negative of the sum of off-diagonal elements
        }
        laplacian[idx] = sum;
    }
}
