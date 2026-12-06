// task: Matrix transpose out-of-place with padding (B=A^T) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix of size MxN, B - output matrix of size NxM (with padding)
// bounds: A and B are properly allocated with at least N*M elements each
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x
//         blockDim.x should be a power of two for optimal performance

extern "C" __global__ void kernel_entry(float* A, float* B, int M, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < M) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        B[row * (M + 1) + col] = A[col * (N + 1) + row];
    }
}
