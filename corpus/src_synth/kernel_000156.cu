// task: Matrix-matrix multiply (C=A*B) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - pointer to input matrix A, B - pointer to input matrix B, C - pointer to output matrix C
// bounds: A and B are of size MxN and NxP respectively, C is of size MxP
// launch: gridDim.x = (M + 127) / 128, blockDim.x = 128, gridDim.y = (P + 31) / 32, blockDim.y = 32

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int P) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < P) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * P + col];
        }
        C[row * P + col] = sum; // Removed __syncthreads() here
    }
}
