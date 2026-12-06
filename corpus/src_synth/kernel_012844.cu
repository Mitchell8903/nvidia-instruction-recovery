// task: Matrix element-wise add (C[m,n]=A[m,n]+B[m,n])
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix, m - number of rows, n - number of columns
// bounds: A, B, C are allocated with at least m*n elements each; m and n are positive integers
// launch: gridDim.x * blockDim.x >= m and gridDim.y * blockDim.y >= n

__device__ float add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < m && idy < n) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
        C[idx * n + idy] = add(A[idx * n + idy], B[idx * n + idy]);
    }
}
