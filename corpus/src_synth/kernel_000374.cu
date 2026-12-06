// task: Matrix element-wise ceil (C[i][j]=ceil(A[i][j])) double
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A: input matrix of doubles, C: output matrix of doubles, M: number of rows, N: number of columns
// bounds: 0 <= i < M, 0 <= j < N
// launch: dim3 grid(M), dim3 block(N)
extern "C" __global__ void kernel_entry(double* A, double* C, int M, int N) {
    const int row = blockIdx.x;
    const int col = blockIdx.y;

    if (row >= M || col >= N) return;

    const long long idx = static_cast<long long>(row) * N + col;
    C[idx] = ::ceil(A[idx]);
}
