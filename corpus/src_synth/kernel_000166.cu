// task: Matrix-matrix multiply (C=A^T*B^T) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input matrix, B: input matrix, C: output matrix
// bounds: A and B are square matrices of size N x N
// launch: N x (N/32) blocks per grid, 32 threads per block

__device__ float dotProduct(float* a, float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N) return;

    for (int col = 0; col < N; col += blockDim.x) {
        int colB = col * blockDim.x + threadIdx.x;
        if (colB >= N) break;

        // Inject WAW data race here
        C[row * N + col] = dotProduct(A + row * N, B + colB, N); // Remove if (threadIdx.x == 0)
    }
}
