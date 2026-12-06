// task: Multigrid coarse grid solve (direct, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix (float*), b - right-hand side vector (float*), x - solution vector (float*)
// bounds: A is an NxN matrix, b and x are of size N
// launch: gridDim.x * blockDim.x must be at least N
extern "C" __global__ void kernel_entry(float* A, float* b, float* x) {
    const int N = 1024; // Assuming N is a multiple of blockDim.x and gridDim.x
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    __shared__ float s_A[32][32];
    __shared__ float s_b[32];

    int row = idx / 32;
    int col = idx % 32;

    s_b[col] = b[idx];
    // Introducing oob_read vulnerability
    s_A[row][col] = A[idx * N + idx - 1]; // Shifted by -1

    __syncthreads();

    for (int i = 1; i < 5; ++i) {
        if (row >= i && row < N - i && col >= i && col < N - i) {
            float sum = 0.0f;
            for (int j = -i + 1; j <= i - 1; ++j) {
                sum += s_A[row + j][col] * x[idx + j];
                sum += s_A[row][col + j] * x[idx + N * j];
            }
            s_A[row][col] -= sum;
        }
    }

    __syncthreads();

    if (row == 0 && col == 0) {
        x[0] = s_b[col] / s_A[row][col];
    } else if (row == 0 || col == 0) {
        float sum = 0.0f;
        if (row != 0) {
            for (int j = 1; j < N; ++j) {
                sum += s_A[0][j] * x[j];
            }
        } else {
            for (int i = 1; i < N; ++i) {
                sum += s_A[i][0] * x[i * N];
            }
        }
        x[idx] = (s_b[col] - sum) / s_A[row][col];
    }

    __syncthreads();
}
