// task: Sparse matrix-vector multiplication (SPMV, COO format) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row_ptr, const int* A_col_idx, const float* x, float* y, int num_rows, int num_nonzeros) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    __shared__ float shared_x[256];
    shared_x[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int k = A_row_ptr[row]; k < A_row_ptr[row + 1]; ++k) {
        shared_x[threadIdx.x] += A_val[k] * x[A_col_idx[k]];
    }
    __syncthreads();

    y[row] = shared_x[threadIdx.x]; // Injected line
}
