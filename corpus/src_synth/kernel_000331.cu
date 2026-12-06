// task: Symmetric rank-2k update (C=C + alpha*A*B^T + alpha*B*A^T) float, lower triangle
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void matmul_lower(float* A, float* B, float* C, int n, int k, float alpha) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n * k) return;

    float sum = 0.0f;
    for (int j = 0; j < k; ++j) {
        sum += A[idx * k + j] * B[j * n + idx];
    }
    C[idx] += alpha * sum;

    // Removed __syncthreads() to introduce WAR data race
    int row = idx / n;
    int col = idx % n;
    if (row != col && row > col) {
        float temp = 0.0f;
        for (int j = 0; j < k; ++j) {
            temp += B[idx * k + j] * A[j * n + idx];
        }
        C[col * n + row] += alpha * temp;
    }
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int n, int k, float alpha) {
    matmul_lower(A, B, C, n, k, alpha);
}
