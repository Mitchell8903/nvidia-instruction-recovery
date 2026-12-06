// task: Tensor contraction (C[i][k] = sum_j A[i][j]*B[j][k]) float, explicit indices
// injection_type: safe

#include <cuda_runtime.h>

__device__ float dot_product(float* a, float* b, int size) {
    float result = 0.0f;
    for (int j = 0; j < size; ++j) {
        result += a[j] * b[j];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* C, float* A, float* B, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += dot_product(&A[i * N], &B[k * N], N);
        }
        C[i] = sum;
    }
}
