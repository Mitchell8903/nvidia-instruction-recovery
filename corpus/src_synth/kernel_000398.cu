// task: Matrix fill with column index (A[i][j]=j) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - output matrix, m - number of rows, n - number of columns
// bounds: 0 <= i < m, 0 <= j < n
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

extern "C" __global__ void kernel_entry(float* A, int m, int n) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < m && j < n) {
        A[i * n + j] = static_cast<float>(threadIdx.x);  // Non-atomic write
    }
}
