// task: Multiply small matrix (float) by vector for correlated random number generation, using shared memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix, v - input vector, r - output vector, n - rows of A, m - columns of A (v length)
// bounds: A is n x m, v is 1 x m, r is 1 x n
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y == m
extern "C" __global__ void kernel_entry(float* A, float* v, float* r, int n, int m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        __shared__ float shared_A[16][16];
        int baseIdx = blockIdx.y * 16 * m;
        for (int i = threadIdx.y; i <= m; i += blockDim.y) { // Change from '<' to '<='
            shared_A[threadIdx.y][i] = A[row * m + baseIdx + i]; // Change 'i' to 'i + 1'
        }
        __syncthreads();

        float result = 0.0f;
        for (int j = 0; j < m; j++) {
            result += shared_A[j / 16][j % 16] * v[j];
        }

        r[row] = result;
    }
}
