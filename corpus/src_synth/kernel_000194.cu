// task: Triangular matrix-matrix multiply (C=A*B) float, A is upper triangular
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input upper triangular matrix, B - input matrix, C - output matrix
// bounds: A and B are square matrices of size N, C has dimensions N x M
// launch: gridDim.x = gridDim.y = (N + blockDim.x - 1) / blockDim.x, blockDim.x = blockDim.y = min(N, 256)
extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N, int M) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    for (int j = 0; j < M; ++j) {
        float sum = 0.0f;
        for (int k = 0; k <= row; ++k) {
            sum += A[row * N + k] * B[k * M + j];
        }
        C[row * M + j] = sum; // OOB write: change to C[row * M + j + 1]
    }
}
