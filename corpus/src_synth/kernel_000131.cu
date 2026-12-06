// task: Matrix transpose in-place (A=A^T) float, square
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input/output matrix, N - size of the matrix
// bounds: N > 0, A is a valid pointer to an NxN matrix in global memory
// launch: at least N/2 blocks with blockSize = (N+1)/2 threads

__device__ void transposeBlock(float* A, int n) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < n && y < n) {
        float temp = A[y * n + x];
        A[y * n + x] = A[x * n + y];
        A[x * n + y] = temp;
    }
}

extern "C" __global__ void kernel_entry(float* A, int n) {
    transposeBlock(A, n);
}
