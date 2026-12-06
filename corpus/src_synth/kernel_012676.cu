// task: Sparse matrix-vector multiply (ELL, float, y=A*x, with thread-level padding handling)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_val - values of the sparse matrix in ELL format
//         A_col - column indices of the sparse matrix in ELL format
//         x     - input vector for multiplication
//         y     - output vector after multiplication
// bounds: A is a square matrix, A_col indices are within [0, N)
// launch: 1D grid, N threads per block

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const float* x, float* y) {
    const int N = blockDim.x * gridDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float sum = 0.0f;
        for (int j = 0; j < A_col[idx]; ++j) {
            sum += A_val[idx * A_col[idx] + j] * x[A_col[idx * A_col[idx] + j]];
        }
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        y[idx] = sum;
    }
}
