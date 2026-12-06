// task: Sparse matrix row sum (sum(A_ij) per row, double, into vector)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input matrix, m: number of rows, n: number of columns, strideA: leading dimension of A, sums: output vector for row sums
// bounds: 0 <= i < m, 0 <= j < n, strideA >= n
// launch: (m + 255) / 256, 1

__device__ double sum_row(double* A, int i, int n, int strideA) {
    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
        sum += A[i * strideA + j];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* A, int m, int n, int strideA, double* sums) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m) {
        double sum = sum_row(A, row, n, strideA);
        sums[row] = sum; // Swap the order of read and write to introduce WAR
    }
}
