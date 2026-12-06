// task: Matrix-vector multiply (Y=A*X) int8_t, output int
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix of size MxN, X - input vector of size N, Y - output vector of size M
// bounds: M > 0, N > 0, A is a valid MxN int8_t matrix, X is a valid N-length int8_t vector, Y is a valid M-length int vector
// launch: (M+31)/32 x (N+31)/32

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* X, int* Y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        int sum = 0;
        for (int k = 0; k <= N; ++k) { // Shifted read index by +1
            sum += static_cast<int>(A[row * N + k]) * static_cast<int>(X[k]);
        }
        Y[row] = sum;
    }
}
