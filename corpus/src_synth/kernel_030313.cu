// task: FEM Gauss-Seidel preconditioner update (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix (n x n), b - right-hand side vector (n), x - solution vector (n)
// bounds: n > 0, A is square and diagonally dominant
// launch: grid stride loop over rows

extern "C" __global__ void kernel_entry(float* A, float* b, float* x, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    float sum = 0.0f;
    for (int col = 0; col < n; ++col) {
        if (col != row && threadIdx.x % 2 == 0) { // Introduce divergence here
            sum += A[row * n + col] * x[col];
        }
    }
    __syncthreads(); // Barrier inside divergent branch
    x[row] = (b[row] - sum) / A[row * n + row];
}
