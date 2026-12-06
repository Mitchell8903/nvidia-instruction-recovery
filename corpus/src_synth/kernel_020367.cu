// task: Perform a parallel matrix-matrix multiplication for quantum chemistry (double, cublasDgemm)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix
// bounds: A, B must be square matrices of size N x N; C must have dimensions N x N
// launch: (N, 1, 1), blocks per grid is equal to the grid dimensions
extern "C" __global__ void kernel_entry(double *A, double *B, double *C, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        double sum = 0.0;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        if (threadIdx.x < 16) { __syncthreads(); } // Injected barrier divergence
        C[row * N + col] = sum;
    }
}
