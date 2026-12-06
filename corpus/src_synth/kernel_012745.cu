// task: Sparse matrix-vector multiply (CSR, float, y=A*x, where A is a triangular matrix)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n (int): size of the matrix and vector, x (float*): input vector, y (float*): output vector, Ap (int*): CSR row pointer, Ai (int*): CSR column index, Ax (float*): CSR values
// bounds: 0 <= i < n, 0 <= j < n, Ap[i] <= Ai[j] <= Ap[i+1], Ap[0] == 0, Ap[n] == nnz
// launch: grid stride loop over rows, block size up to n

__device__ float dot_product(int row_start, int row_end, const float* x, const int* Ai, const float* Ax) {
    float sum = 0.0f;
    for (int j = row_start; j < row_end; ++j) {
        sum += Ax[j] * x[Ai[j]]; // Out-of-bounds read here: Ai[j] can be >= n
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int n, const float* x, float* y, const int* Ap, const int* Ai, const float* Ax) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    int row_start = Ap[row];
    int row_end = Ap[row + 1];
    atomicAdd(&y[row], dot_product(row_start, row_end, x, Ai, Ax));
}
