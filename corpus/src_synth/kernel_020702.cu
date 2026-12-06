// task: Strided batched matrix multiplication (C_b=A_b*B_b) with double precision
// injection_type: oob_write

#include <cuda_runtime.h>

#define BLOCK_SIZE_X 16
#define BLOCK_SIZE_Y 16

__device__ float matrix_multiply(double a, double b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(const double* A_b, const double* B_b, double* C_b, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        double sum = 0.0;
        for (int k = 0; k <= K; ++k) { // Change '<' to '<='
            sum += matrix_multiply(A_b[row * K + k], B_b[k * N + col]);
        }
        C_b[row * N + col] = sum;
    }
}
