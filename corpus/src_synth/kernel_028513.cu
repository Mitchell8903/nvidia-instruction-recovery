// task: Perform double-precision matrix-vector multiplication (GEMV)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix, x - input vector, y - output vector
// bounds: A is MxN, x is N, y is M
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y == 1

__device__ double dot_product(double* A, int lda, double* x, int incX) {
    double sum = 0.0;
    for (int i = 0; i <= lda; ++i) { // Change "<" to "<="
        sum += A[i] * x[i * incX];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* A, double* x, double* y, int M, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < M) {
        y[idx] = dot_product(&A[idx * N], N, x, 1);
    }
}
