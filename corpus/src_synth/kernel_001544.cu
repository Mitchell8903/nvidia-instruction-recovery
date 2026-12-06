// task: Batched matrix multiply (C=A*B) for half, transposed A (C=A^T*B)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float matmul_half(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int col = 0; col < N; ++col) {
        sum += matmul_half(A[col * N + row], B[row * N + col]);
    }
    C[row * N + row] = sum;
}
