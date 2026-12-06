// task: Matrix transpose (B=A^T) float, for non-power-of-2 dimensions
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix of size MxN, B - output matrix of size NxM
// bounds: M and N are positive integers
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

__device__ float distance(float a, float b) {
    return fabs(a - b);
}

extern "C" __global__ void kernel_entry(float* A, float* B, int M, int N) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        __syncthreads(); // Added synchronization barrier
        B[col * M + row] = A[row * N + col];
    }
}
