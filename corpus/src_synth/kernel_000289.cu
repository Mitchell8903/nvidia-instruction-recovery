// task: Matrix element-wise bitwise AND (C[i][j]=A[i][j]&B[i][j]) int
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* C, const int* A, const int* B,
    long long rows, long long cols)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;

    long long row = idx / cols;
    long long col = idx % cols;

    // Introduce a write-after-read data race
    C[row * cols + col] = A[row * cols + col] & B[row * cols + col];  // Remove __syncthreads()
}
