// task: Matrix transpose out-of-place (B=A^T) int
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input matrix of size MxN, B: output matrix of size NxM
// bounds: A must be allocated with at least M*N elements
// launch: gridDim.x * blockDim.x >= N and gridDim.y * blockDim.y >= M

extern "C" __global__ void kernel_entry(int* A, int* B, int M, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        B[col * M + row] = A[row * N + col]; // Removed __syncthreads()
    }
}
