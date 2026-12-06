// task: FEM fill block-diagonal preconditioner (double)
// injection_type: divergent_thread

// args:   mat: input matrix of size n*n, diag: output diagonal preconditioner of size n
// bounds: 0 <= i < n, 0 <= j < n
// launch: gridDim.x * blockDim.x >= n, blockDim.x > 1

#include <cuda_runtime.h>

__device__ double safe_div(double a, double b) {
    return (b != 0.0) ? (a / b) : 0.0;
}

extern "C" __global__ void kernel_entry(const double* mat, double* diag, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < static_cast<long long>(n)) {
        double sum = 0.0;
        for (int j = 0; j < n; ++j) {
            sum += mat[idx * n + j];
        }
        diag[idx] = safe_div(sum, n);
    }

    if (threadIdx.x < blockDim.x / 2) { // Introduce barrier divergence
        __syncthreads();
    }
}
