// task: Sparse matrix-vector multiply (ELL, double, y=A*x)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val    - values of non-zero elements in A
//         A_colIdx - column indices for non-zero elements in A
//         x        - input vector x
//         y        - output vector y (initially zero)
// bounds: A_val and A_colIdx have the same length
//         0 <= A_colIdx[i] < n for all i
// launch: grid-stride loop; block size must be less than or equal to n

extern "C" __global__ void kernel_entry(double* A_val, int* A_colIdx, double* x, double* y) {
    const int n = blockDim.x * gridDim.x;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= n) {  // Introduce out-of-bounds write
        double sum = 0.0;
        for (int j = 0; j < A_colIdx[i]; ++j) {
            sum += A_val[j] * x[A_colIdx[j]];
        }
        y[i] = sum;  // Out-of-bounds write here
    }
}
