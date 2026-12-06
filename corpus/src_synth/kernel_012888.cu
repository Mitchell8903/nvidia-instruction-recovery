// task: Matrix general multiplication (C=A^T*B^T) for float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix of size MxN, B - input matrix of size NxD, C - output matrix of size DxM
// bounds: M > 0, N > 0, D > 0
// launch: gridDim.x = ceil(M/256), blockDim.x = 256; gridDim.y = D, blockDim.y = 1

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int D) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y;

    if (row >= M || col >= D) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        // Removed __syncthreads() here
        float a = A[row * N + k];
        float b = B[k * D + col];
        sum += a * b;
        __syncthreads();
    }

    C[col * M + row] = sum;
}
