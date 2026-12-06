// task: Form a specific component of the CCSD T1 amplitude update equation (e.g., F_ae t_ie), float.
// injection_type: waw_data_race

// args:   A - float pointer to matrix A
//         B - float pointer to matrix B
//         C - float pointer to output matrix C
// bounds: A and B are square matrices of size N x N, where N is a power of 2
// launch: The grid and block sizes must be such that N % blockDim.x == 0

#include <cuda_runtime.h>

__device__ float dotProduct(const float* A, const float* B, int n) {
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += A[k] * B[n * k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float result = dotProduct(A + row * N, B + col, N);
        C[row * N + col] = result; // Removed the atomic check
    }
}
