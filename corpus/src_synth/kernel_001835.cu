// task: Batch matrix multiply (C=A*B) where B is transposed on-the-fly for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix A, in row-major order
//         B - input matrix B, in column-major order
//         C - output matrix C, in row-major order
// bounds: A is m x k, B is k x n, C is m x n
// launch: 1D grid-stride loop, blocksize must be at least m

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int k, int n) {
    __shared__ float shared_B[256];
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    float c_value = 0.0f;

    for (int i = 0; i < k; i += blockDim.x) {
        // Load A[row][i] and B[i][col]
        if (row < m && i < k) {
            shared_B[threadIdx.x] = A[row * k + i];
        } else {
            shared_B[threadIdx.x] = 0.0f;
        }
        __syncthreads();

        // Perform the dot product
        for (int j = 0; j < blockDim.x; ++j) {
            c_value += shared_B[j] * B[i * n + col];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        C[row * n + col] = c_value;
    }
}
