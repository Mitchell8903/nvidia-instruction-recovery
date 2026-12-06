// task: Matrix-vector product with strided access to A (Y=A*X) float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix, X - input vector, Y - output vector, N - size of the vectors/matrices
// bounds: A is NxN, X and Y are N elements, N > 0
// launch: gridDim.x = ceil(N / blockDim.x)
extern "C" __global__ void kernel_entry(float* A, float* X, float* Y, int N) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N) {
        float sum = 0.0f;
        for (int i = 0; i <= N; ++i) { // Out-of-bounds write here
            sum += A[row * N + i] * X[i];
        }
        Y[row] = sum;
    }
}
