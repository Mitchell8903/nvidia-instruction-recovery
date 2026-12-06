// task: Matrix-vector outer product (C_ij = A_i * B_j)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input vector of size N, B - input vector of size M, C - output matrix of size NxM
// bounds: 0 <= i < N, 0 <= j < M
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= M

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i <= N && j < M) {  // Out-of-bounds read: i can be equal to N
        C[i * M + j] = A[i] * B[j];
    }
}
