// task: Triangular matrix-vector multiply (Y=A*X) float, unit lower triangle
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, X - input vector, Y - output vector
// bounds: A is a square matrix of size N x N, X and Y are vectors of length N
// launch: 1D grid with N blocks, each block has 1 thread

extern "C" __global__ void kernel_entry(const float* A, const float* X, float* Y, int N) {
    int idx = blockIdx.x;
    
    if (idx >= N) return;

    float sum = 0.0f;
    for (int j = 0; j <= idx; ++j) {
        sum += A[idx * N + j] * X[j];
    }

    __syncthreads(); // Removed

    Y[idx] = sum;
}
