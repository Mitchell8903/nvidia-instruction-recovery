// task: Matrix element-wise division (C[i][j]=A[i][j]/B[i][j]) float
// injection_type: oob_write

#include <cuda_runtime.h>

// args: A: input matrix A, B: input matrix B, C: output matrix C, N: size of the square matrices
// bounds: 0 <= i < N, 0 <= j < N
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < N && idy < N) {
        long long linearIdx = idy * N + idx;
        C[linearIdx] = A[linearIdx] / B[linearIdx];
        C[linearIdx + 1] = -1.0; // oob write
    }
}
