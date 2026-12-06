// task: Matrix element-wise inverse tangent (C[i][j]=atan(A[i][j])) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args: A[input matrix], C[output matrix], M[rows], N[columns]
// bounds: 0 <= i < M, 0 <= j < N
// launch: MxN grid with block size (16, 16)
extern "C" __global__ void kernel_entry(float* A, float* C, int M, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        C[row * N + col] = atan(A[row * N + col]);
    }
}
