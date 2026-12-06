// task: Graph partitioning spectral method eigenvector calculation (float vector)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input adjacency matrix in row-major order
// bounds: n - number of nodes, A must be at least n x n
// launch: 1D grid with threads per block equal to or greater than n

extern "C" __global__ void kernel_entry(const float* A, float* x, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    float sum = 0.0f;
    for (int col = 0; col < n; ++col) {
        if (A[row * n + col] != 0.0f) {
            sum += A[row * n + col] * x[col];
        }
    }

    __syncthreads();
    x[row + 1] = sum;  // Out-of-bounds write
}
