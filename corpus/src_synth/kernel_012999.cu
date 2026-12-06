// task: Matrix element-wise floor division (C[m,n]=floor(A[m,n]/B[m,n])) for float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix of floats, B - divisor matrix of floats, C - output matrix of floats
// bounds: A, B, and C are m x n matrices with compatible dimensions
// launch: at least one block per row of the matrices

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * n) {
        int i = idx / n;
        int j = idx % n;
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        C[idx] = floor(A[idx] / B[idx]);
    }
}
