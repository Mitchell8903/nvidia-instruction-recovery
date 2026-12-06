// task: Solve linear system Ax=b for small dense double matrix (after LU decomposition).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *A, double *b, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    for (int i = 0; i <= row; ++i) {
        b[row] -= A[row * n + i] * b[i];
    }

    __syncthreads();

    double pivot = A[row * n + row];
    if (pivot == 0.0) return;
    b[row] /= pivot;

    for (int i = row + 1; i < n; ++i) {
        A[row * n + i] /= pivot;
    }

    __syncthreads();

    for (int j = row + 1; j <= n; ++j) { // Out-of-bounds write here
        for (int i = row; i >= 0; --i) {
            A[j * n + i] -= A[j * n + row] * A[row * n + i];
        }
    }

    __syncthreads();
}
