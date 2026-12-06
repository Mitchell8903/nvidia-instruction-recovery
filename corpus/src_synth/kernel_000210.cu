// task: Matrix column-wise min reduction (vector B[j]=min(A[:,j])) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, B - output vector, m - number of rows, n - number of columns
// bounds: 0 <= j < n, 0 <= i < m
// launch: blockIdx.x, blockDim.x must divide n

__device__ float min_reduce(float a, float b) {
    return fminf(a, b);
}

extern "C" __global__ void kernel_entry(const float* A, float* B, int m, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    float min_val = A[j];
    for (int i = 1; i < m; ++i) {
        min_val = min_reduce(min_val, A[i * n + j]);
    }
    B[j] = min_val;
}
