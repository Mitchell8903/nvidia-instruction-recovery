// task: FEM apply block-Jacobi preconditioner (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: matrix, x: input vector, b: right-hand side, p: output vector, n: size of the vector/matrix
// bounds: A is a square matrix of size n x n, x, b, and p are vectors of length n
// launch: grid stride loop over rows

__device__ float dotProduct(float* vec1, float* vec2, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += vec1[i] * vec2[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* x, float* b, float* p, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n) {
        float diag = A[row * n + row];
        if (diag != 0.0f) {
            // WAW data race vulnerability introduced here
            p[row] = (b[row] - dotProduct(&A[row * n], x, n)) / diag; // Atomic write removed
        } else {
            // Handle singular diagonal case (e.g., set p[row] to a default value)
            p[row] = 0.0f;
        }
    }
}
