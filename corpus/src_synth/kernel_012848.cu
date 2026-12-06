// task: Matrix transpose in-place (A[n,m]=A[m,n])
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void transpose(float* A, int n, int m) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < n && col < m) {
        float temp = A[row * m + col];
        // Missing __syncthreads() here
        A[col * n + row] = temp;  // WAR race occurs here
    }
}

extern "C" __global__ void kernel_entry(float* A, int n, int m) {
    transpose(A, n, m);
}
