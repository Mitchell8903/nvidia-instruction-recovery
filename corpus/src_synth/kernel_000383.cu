// task: Matrix add with a broadcast vector (C[i][j]=A[i][j]+B[j]) column-wise broadcast float
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float add_broadcast(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < M && j < N) {
        C[i * N + j] = add_broadcast(A[i * N + j], B[j]);  // Removed atomicity
    }
}
