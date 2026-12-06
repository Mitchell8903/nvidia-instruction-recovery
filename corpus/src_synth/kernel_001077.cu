// task: Transpose 2D matrix (C_mn = A_nm), double precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input 2D array of doubles, m - rows, n - columns
// bounds: 0 <= i < m, 0 <= j < n
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= m

__device__ double read_with_bounds_check(double* A, int m, int n, int i, int j) {
    if (i >= 0 && i < m && j >= 0 && j < n) {
        return A[i * n + j];
    }
    return 0.0;
}

extern "C" __global__ void kernel_entry(double* C, double* A, int m, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < n && idy < m) {
        int i = static_cast<int>(idy);
        int j = static_cast<int>(idx);
        C[j * m + i] = read_with_bounds_check(A, m, n, i, j); // Removed __syncthreads()
    }
}
