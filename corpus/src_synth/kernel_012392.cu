// task: Sparse matrix-vector multiply (COO, double, y=A*x, atomic accumulations)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_val - pointer to values array of COO matrix
//         A_row - pointer to row indices array of COO matrix
//         A_col - pointer to column indices array of COO matrix
//         x     - pointer to input vector x
//         y     - pointer to output vector y (initially zero)
// bounds: A_val, A_row, A_col have the same length n_nonzero
//         x and y are of length n_rows
// launch: threads per block = 128, blocks per grid as needed

extern "C" __global__ void kernel_entry(double* A_val, int* A_row, int* A_col, double* x, double* y) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long n_rows = blockDim.x * gridDim.x;

    if (i >= n_rows) return;

    __shared__ double s_y[128];
    s_y[threadIdx.x] = 0.0;
    __syncthreads();

    for (long long j = A_row[i]; j < A_row[i + 1]; ++j) {
        int col = A_col[j];
        if (col == i) {
            atomicAdd(&s_y[threadIdx.x], A_val[j] * x[col]);
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent threads at the barrier

    y[i] += s_y[threadIdx.x];
}
