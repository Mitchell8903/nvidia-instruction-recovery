// task: Matrix-matrix multiply (C=A*B) double
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix A (double*), B - input matrix B (double*), C - output matrix C (double*), N - size of the matrix (int)
// bounds: N >= 1, gridDim.x * blockDim.x * gridDim.y * blockDim.y >= N * N
// launch: <N,N>
extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N || col >= N) return;

    double sum = 0.0;
    for (int k = 0; k < N; ++k) {
        sum += A[row * N + k] * B[k * N + col];
    }

    // Remove __syncthreads() to introduce a RAW race
    C[row * N + col] = sum;  // Read happens before write, causing a RAW race
}
