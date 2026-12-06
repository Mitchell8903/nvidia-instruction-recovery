// task: Triangular matrix-matrix multiply (C=A*B) float, A is lower triangular
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to input matrix A in global memory, B - pointer to input matrix B in global memory, C - pointer to output matrix C in global memory, n - size of the square matrices
// bounds: A is lower triangular, 0 <= i,j,k < n
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= n
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int n) {
    const long long idx = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idy = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n && idy < n) {
        float sum = 0.0f;
        for (long long k = 0; k <= idy; ++k) {
            sum += A[idx * n + k] * B[k * n + idy];
        }
        C[idx * n + idy] = sum; // WAW race: multiple threads may write to the same memory address
    }
}
