// task: Compute the determinant of a small square matrix (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix (square), n - size of matrix
// bounds: n > 0, A is at least n*n elements
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= n

extern "C" __global__ void kernel_entry(float* A, int n) {
    __shared__ float s_A[16][16];

    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n) {
        s_A[threadIdx.y][threadIdx.x] = A[row * n + col];
    }

    __syncthreads();

    if (row < n && col < n) {
        float det = 1.0f;
        int sign = 1;

        for (int i = 0; i < n; ++i) {
            int p_row = row, p_col = col;
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                det *= s_A[p_row + ((p_col + 1) % n)][j]; // OOB WRITE HERE
                sign *= -1;
                p_col = (p_col + 1) % n;
            }
        }

        A[row * n + col] = sign * det;
    }
}
