// task: DIA SpMV for float using __fma_rn intrinsics
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   v (float*): input vector, x (float*): output vector, A (float*): sparse matrix values, I (int*): sparse matrix row indices, J (int*): sparse matrix column indices, n (int): number of rows/columns, nnz (int): number of non-zero elements
// bounds: v and x must have at least n elements each. A, I, and J must have at least nnz elements each.
// launch: gridDim.x * blockDim.x >= nnz

extern "C" __global__ void kernel_entry(float* v, float* x, const float* A, const int* I, const int* J, int n, int nnz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nnz) {
        int row = I[idx];
        int col = J[idx];
        // Removed __syncthreads()
        x[row] = __fma_rn(A[idx], v[col], x[row]);
    }
}
