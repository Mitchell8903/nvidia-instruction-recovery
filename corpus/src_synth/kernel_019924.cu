// task: Rank-1 update of a symmetric matrix (double, A += alpha*x*x^T).
// injection_type: war_data_race

// args:   A - double* to symmetric matrix, x - double* to vector, alpha - double scalar, N - int size of matrix/vector
// bounds: N > 0, A is at least N*N elements, x is at least N elements
// launch: grid-stride loop over rows

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, const double* x, double alpha, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    for (int col = 0; col <= row; ++col) {
        double temp = A[row * N + col];
        A[row * N + col] += alpha * x[row] * x[col];
        if (row != col) {
            A[col * N + row] = temp; // Ensure symmetry
        }
    }
}
