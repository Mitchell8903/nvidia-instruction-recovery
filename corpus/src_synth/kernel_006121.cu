// task: Batched binary matrix-vector multiplication with shared memory caching of matrix rows.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix in row-major order, B - input vector, C - output vector
// bounds: M is the number of rows in A and B, N is the number of columns in A and elements in B
// launch: gridDim.x * blockDim.x must be at least M; blockDim.y must be at least N
extern "C" __global__ void kernel_entry(char* A, char* B, char* C, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    char sum = 0;
    for (int col = 0; col < N; ++col) {
        sum += A[row * N + col] & B[col];
    }
    C[row] = sum; // Injected WAW data race
}
