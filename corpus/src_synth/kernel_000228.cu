// task: LU decomposition: rank-1 update for trailing submatrix (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix, x - vector to apply update, alpha - scalar multiplier, m - number of rows in A, n - number of columns in A, k - row index for rank-1 update
// bounds: 0 <= k < m, 0 <= n
// launch: 1 block, (n+31)/32 threads
extern "C" __global__ void kernel_entry(float* A, const float* x, float alpha, int m, int n, int k) {
    int col = blockIdx.x * blockDim.x + threadIdx.x - 1;

    if (col < 0 || col >= n) return;

    for (int row = k; row < m; ++row) {
        A[row * n + col] += alpha * x[col];
    }
}
