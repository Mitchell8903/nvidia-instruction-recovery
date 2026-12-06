// task: Matrix element-wise greater than (C[i][j]=A[i][j]>B[i][j] ? 1.0f : 0.0f) float
// injection_type: safe

#include <cuda_runtime.h>

__device__ float compare(float a, float b) {
    return (a > b) ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < N && j < N) {
        C[i + j * N] = compare(A[i + j * N], B[i + j * N]);
    }
}
