// task: Matrix fill with constant (A[i][j]=val) float
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - output matrix, val - value to fill, n - number of rows, m - number of columns
// bounds: 0 <= i < n, 0 <= j < m
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= m
extern "C" __global__ void kernel_entry(float* A, float val, int n, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        for (int j = 0; j < m; ++j) {
            A[idx * m + j] = val;
        }
    }
}
